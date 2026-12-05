//! [EIP-8298] `SETCODEFROM` (`0xA7`): adopt the code hash of an existing deployed contract.
//!
//! The instruction only records a *pending* code hash for the current account. The host
//! writes it when the top-level frame ends successfully (see
//! `JournalTr::apply_pending_codes`) or, for an account under construction, when its
//! creation completes (see `return_create`).
//!
//! [EIP-8298]: https://eips.ethereum.org/EIPS/eip-8298

use crate::InstructionContext as Ictx;
use crate::{
    instructions::utility::IntoAddress,
    interpreter_types::{InputsTr, InterpreterTypes as ITy, LegacyBytecode, RuntimeFlag, StackTr},
    Host, InstructionExecResult as Result, InstructionResult,
};
use context_interface::host::LoadError;
use primitives::{
    address,
    eip8038::{ACCOUNT_WRITE, COLD_ACCOUNT_ACCESS, WARM_ACCESS},
    Address, B256, KECCAK_EMPTY, U256,
};

/// Contracts the protocol calls from `SYSTEM_ADDRESS` during block processing (Prague
/// set: EIP-4788, EIP-2935, EIP-7002, EIP-7251). `SETCODEFROM` halts in their frames.
// ponytail: fixed Prague list; extend when a fork adds another system contract.
pub const SYSTEM_CONTRACTS: [Address; 4] = [
    address!("0x000F3df6D732807Ef1319fB7B8bB8522d0Beac02"),
    address!("0x0000F90827F1C53a10cb7A02335B175320002935"),
    address!("0x00000961Ef480Eb55e80D19ad83579A64c007002"),
    address!("0x0000BBdDc7CE488642fb579F8B00f3a590007251"),
];

/// `SETCODEFROM_SOURCE_GAS` for a warm source; a cold source adds the cold premium.
pub const SOURCE_GAS_WARM: u64 = WARM_ACCESS + WARM_ACCESS;
/// `SETCODEFROM_SOURCE_GAS` for a cold source.
pub const SOURCE_GAS_COLD: u64 = COLD_ACCOUNT_ACCESS + WARM_ACCESS;
/// `SETCODEFROM_CURRENT_ACCESS_GAS`.
pub const CURRENT_ACCESS_GAS: u64 = WARM_ACCESS;
/// `SETCODEFROM_WRITE_GAS`.
pub const WRITE_GAS: u64 = ACCOUNT_WRITE;

/// Implements the `SETCODEFROM` instruction.
///
/// Halts (before any gas is charged or `source` accessed) when the EIP is inactive, in a
/// static context, for a system contract, or when the frame does not execute the current
/// account's own code. Otherwise pushes `1` and records a pending code hash for a valid
/// source, or pushes `0`.
pub fn setcodefrom<IT: ITy, H: Host + ?Sized>(mut context: Ictx<'_, H, IT>) -> Result {
    if !context.host.is_eip8298_enabled() {
        return Err(InstructionResult::OpcodeNotFound);
    }
    if context.interpreter.runtime_flag.is_static() {
        return Err(InstructionResult::StateChangeDuringStaticCall);
    }
    let current = context.interpreter.input.target_address();
    if SYSTEM_CONTRACTS.contains(&current) {
        return Err(InstructionResult::OpcodeNotFound);
    }
    let Some(current_code_hash) = own_code_hash(&mut context)? else {
        return Err(InstructionResult::OpcodeNotFound);
    };

    popn_top!([], top, context.interpreter);
    let source = top.into_address();

    // 1. SETCODEFROM_SOURCE_GAS. The cold premium is only loaded if it can be paid, so
    // an unpaid charge leaves `source` unaccessed.
    gas!(context.interpreter, SOURCE_GAS_WARM);
    let cold_premium = SOURCE_GAS_COLD - SOURCE_GAS_WARM;
    let skip_cold_load = context.interpreter.gas.remaining() < cold_premium;
    // Reads `source`'s own code: an EIP-7702 delegation is never followed.
    let (source_hash, source_code, is_cold) =
        match context
            .host
            .load_account_info_skip_cold_load(source, true, skip_cold_load)
        {
            Ok(account) => (
                account.code_hash,
                account.code.clone().unwrap_or_default(),
                account.is_cold,
            ),
            Err(LoadError::ColdLoadSkipped) => return Err(InstructionResult::OutOfGas),
            Err(LoadError::DBError) => return Err(InstructionResult::FatalExternalError),
        };
    if is_cold {
        gas!(context.interpreter, cold_premium);
    }

    // A nonexistent account reads as `KECCAK_EMPTY` here; zero is rejected as well so a
    // host that reports a missing account's hash as zero cannot install it.
    let is_valid = source_hash != KECCAK_EMPTY
        && source_hash != B256::ZERO
        && !source_code.is_empty()
        && source_code.original_byte_slice().first() != Some(&0xEF)
        && !context.host.is_created_in_current_tx(source);
    if !is_valid {
        *top = U256::ZERO;
        return Ok(());
    }

    // 2. SETCODEFROM_CURRENT_ACCESS_GAS.
    gas!(context.interpreter, CURRENT_ACCESS_GAS);
    // 3. SETCODEFROM_WRITE_GAS, unless the recording changes nothing.
    let baseline = context
        .host
        .pending_code_hash(current)
        .unwrap_or(current_code_hash);
    if source_hash != baseline {
        gas!(context.interpreter, WRITE_GAS);
    }

    context
        .host
        .set_pending_code(current, source_hash, source_code);
    *top = U256::from(1);
    Ok(())
}

/// Returns the current account's code hash if the frame executes the account's own code,
/// `None` otherwise:
///
/// - no code: the frame must be the account's creation frame;
/// - an EIP-7702 delegation indicator: the frame's code hash must equal the named
///   account's code hash (that account is already warm);
/// - other code: the frame's code hash must equal the account's code hash.
fn own_code_hash<IT: ITy, H: Host + ?Sized>(
    context: &mut Ictx<'_, H, IT>,
) -> core::result::Result<Option<B256>, InstructionResult> {
    let current = context.interpreter.input.target_address();
    let frame_hash = context.interpreter.bytecode.bytecode_hash();
    // Load without warming: the current account is always warm.
    let (code_hash, delegate) = match load_warm(context.host, current)? {
        Some((hash, delegate)) => (hash, delegate),
        None => return Ok(None),
    };

    let is_own = if code_hash == KECCAK_EMPTY {
        // Only a creation frame has no bytecode address.
        context.interpreter.input.bytecode_address().is_none()
    } else if let Some(delegate) = delegate {
        match load_warm(context.host, delegate)? {
            Some((delegate_hash, _)) => frame_hash == Some(delegate_hash),
            None => false,
        }
    } else {
        frame_hash == Some(code_hash)
    };
    Ok(is_own.then_some(code_hash))
}

/// Reads a warm account's code hash and delegation target. Returns `None` if the account
/// is cold, in which case it is not loaded.
fn load_warm<H: Host + ?Sized>(
    host: &mut H,
    address: Address,
) -> core::result::Result<Option<(B256, Option<Address>)>, InstructionResult> {
    match host.load_account_info_skip_cold_load(address, true, true) {
        Ok(account) => Ok(Some((
            account.code_hash,
            account
                .code
                .as_ref()
                .and_then(|code| code.eip7702_address()),
        ))),
        Err(LoadError::ColdLoadSkipped) => Ok(None),
        Err(LoadError::DBError) => Err(InstructionResult::FatalExternalError),
    }
}

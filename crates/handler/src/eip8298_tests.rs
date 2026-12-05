//! EIP-8298 `SETCODEFROM` end-to-end tests.

use crate::{ExecuteCommitEvm, ExecuteEvm, MainBuilder, MainContext, MainnetEvm};
use bytecode::{opcode::*, Bytecode};
use context::{Context, TxEnv};
use context_interface::{
    result::{ExecutionResult, HaltReason, Output},
    ContextTr, Database,
};
use database::InMemoryDB;
use primitives::{address, hardfork::SpecId, Address, Bytes, TxKind, B256, KECCAK_EMPTY, U256};
use state::AccountInfo;

const CALLER: Address = address!("0x1000000000000000000000000000000000000001");
const TEMPLATE: Address = address!("0x2000000000000000000000000000000000000002");
const ADOPTER: Address = address!("0x3000000000000000000000000000000000000003");
const PARENT: Address = address!("0x4000000000000000000000000000000000000004");
const LIBRARY: Address = address!("0x5000000000000000000000000000000000000005");
const EOA: Address = address!("0x6000000000000000000000000000000000000006");
const BEACON_ROOTS: Address = address!("0x000F3df6D732807Ef1319fB7B8bB8522d0Beac02");

/// Template runtime: returns the 32-byte word 42.
const TEMPLATE_CODE: [u8; 10] = [PUSH1, 0x2a, PUSH1, 0, MSTORE, PUSH1, 32, PUSH1, 0, RETURN];

type Evm = MainnetEvm<context::Context<context::BlockEnv, TxEnv, context::CfgEnv, InMemoryDB>>;

fn push20(address: Address) -> Vec<u8> {
    let mut code = vec![PUSH20];
    code.extend_from_slice(address.as_slice());
    code
}

/// `SSTORE(0, SETCODEFROM(source)); STOP`
fn adopt(source: Address) -> Vec<u8> {
    let mut code = push20(source);
    code.extend([SETCODEFROM, PUSH1, 0, SSTORE, STOP]);
    code
}

/// `SETCODEFROM(source); STOP` (child for gas boundary calls)
fn adopt_only(source: Address) -> Vec<u8> {
    let mut code = push20(source);
    code.extend([SETCODEFROM, STOP]);
    code
}

/// Stores `SETCODEFROM(source)` at `ok_slot` and its gas cost plus 5 at `gas_slot`.
fn measure(source: Address, ok_slot: u8, gas_slot: u8) -> Vec<u8> {
    let mut code = push20(source);
    code.extend([
        GAS,
        SWAP1,
        SETCODEFROM,
        GAS,
        SWAP1,
        PUSH1,
        ok_slot,
        SSTORE,
        SWAP1,
        SUB,
        PUSH1,
        gas_slot,
        SSTORE,
    ]);
    code
}

/// `SSTORE(slot, <op>(gas, target, 0, 0, 0, 0)); STOP` for CALL, STATICCALL or DELEGATECALL.
fn call(op: u8, target: Address, gas: u32, slot: u8) -> Vec<u8> {
    let mut code = vec![PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH1, 0];
    if op == CALL {
        code.extend([PUSH1, 0]);
    }
    code.extend(push20(target));
    code.push(PUSH4);
    code.extend(gas.to_be_bytes());
    code.extend([op, PUSH1, slot, SSTORE]);
    code
}

fn with_stop(mut code: Vec<u8>) -> Vec<u8> {
    code.push(STOP);
    code
}

fn insert(db: &mut InMemoryDB, address: Address, code: Bytecode) {
    db.insert_account_info(
        address,
        AccountInfo {
            code_hash: code.hash_slow(),
            code: Some(code),
            ..Default::default()
        },
    );
}

fn legacy(code: impl Into<Vec<u8>>) -> Bytecode {
    Bytecode::new_legacy(Bytes::from(code.into()))
}

fn template_hash() -> B256 {
    legacy(TEMPLATE_CODE).hash_slow()
}

fn evm_with(spec: SpecId, enabled: bool, accounts: &[(Address, Bytecode)]) -> Evm {
    let mut db = InMemoryDB::default();
    db.insert_account_info(
        CALLER,
        AccountInfo {
            balance: U256::from(10).pow(U256::from(18)),
            ..Default::default()
        },
    );
    insert(&mut db, TEMPLATE, legacy(TEMPLATE_CODE));
    for (address, code) in accounts {
        insert(&mut db, *address, code.clone());
    }
    Context::mainnet()
        .modify_cfg_chained(|cfg| {
            cfg.set_spec_and_mainnet_gas_params(spec);
            cfg.enable_eip8298 = enabled;
            cfg.disable_nonce_check = true;
        })
        .with_db(db)
        .build_mainnet()
}

fn new_evm(accounts: &[(Address, Bytecode)]) -> Evm {
    evm_with(SpecId::PRAGUE, true, accounts)
}

fn tx(kind: TxKind, data: Bytes) -> TxEnv {
    TxEnv::builder()
        .caller(CALLER)
        .kind(kind)
        .data(data)
        .gas_limit(1_000_000)
        .build()
        .unwrap()
}

fn call_tx(to: Address) -> TxEnv {
    tx(TxKind::Call(to), Bytes::new())
}

fn code_hash(evm: &mut Evm, address: Address) -> B256 {
    evm.ctx
        .db_mut()
        .basic(address)
        .unwrap()
        .map_or(KECCAK_EMPTY, |info| info.code_hash)
}

fn slot(evm: &mut Evm, address: Address, slot: u64) -> U256 {
    evm.ctx.db_mut().storage(address, U256::from(slot)).unwrap()
}

fn assert_success(result: &ExecutionResult) {
    assert!(result.is_success(), "{result:?}");
}

#[test]
fn disabled_or_pre_prague_halts_like_undefined_opcode() {
    for (spec, enabled) in [(SpecId::PRAGUE, false), (SpecId::CANCUN, true)] {
        let mut evm = evm_with(spec, enabled, &[(ADOPTER, legacy(adopt(TEMPLATE)))]);
        let result = evm.transact_commit(call_tx(ADOPTER)).unwrap();
        assert!(
            matches!(
                result,
                ExecutionResult::Halt {
                    reason: HaltReason::OpcodeNotFound,
                    ..
                }
            ),
            "{spec:?} {enabled}: {result:?}"
        );
    }
}

#[test]
fn gas_schedule_matches_spec_table() {
    let empty = address!("0x7000000000000000000000000000000000000007");
    let twin = address!("0x8000000000000000000000000000000000000008");
    // (case, source, pre-warm source, expected success, expected cost)
    let cases = [
        ("invalid cold", empty, false, false, 3100),
        ("invalid warm", empty, true, false, 200),
        ("unchanged cold", twin, false, true, 3200),
        ("unchanged warm", twin, true, true, 300),
        ("set cold", TEMPLATE, false, true, 12200),
        ("set warm", TEMPLATE, true, true, 9300),
    ];
    for (case, source, warm, ok, cost) in cases {
        // `twin` holds the adopter's code, so adopting it leaves the code hash unchanged.
        let code = legacy(with_stop(measure(source, 0, 1)));
        let mut evm = new_evm(&[(ADOPTER, code.clone()), (twin, code)]);
        let warm_list = warm.then(|| context::transaction::AccessListItem {
            address: source,
            storage_keys: vec![],
        });
        let tx = TxEnv::builder()
            .caller(CALLER)
            .kind(TxKind::Call(ADOPTER))
            .gas_limit(1_000_000)
            .access_list(warm_list.into_iter().collect::<Vec<_>>().into())
            .build()
            .unwrap();
        assert_success(&evm.transact_commit(tx).unwrap());
        assert_eq!(slot(&mut evm, ADOPTER, 0), U256::from(ok), "{case}");
        assert_eq!(slot(&mut evm, ADOPTER, 1), U256::from(cost + 5), "{case}");
    }
}

#[test]
fn unchanged_and_repeated_recordings_skip_write_gas() {
    // The current account as source (warm, own code hash): 300.
    let mut code = measure(ADOPTER, 0, 1);
    // Record TEMPLATE, then repeat it: the repeat matches the pending hash, 300.
    code.extend(adopt_only(TEMPLATE));
    code.pop();
    code.push(POP);
    code.extend(measure(TEMPLATE, 2, 3));
    code.push(STOP);
    let mut evm = new_evm(&[(ADOPTER, legacy(code))]);
    assert_success(&evm.transact_commit(call_tx(ADOPTER)).unwrap());
    assert_eq!(slot(&mut evm, ADOPTER, 0), U256::from(1));
    assert_eq!(slot(&mut evm, ADOPTER, 1), U256::from(300 + 5));
    assert_eq!(slot(&mut evm, ADOPTER, 2), U256::from(1));
    assert_eq!(slot(&mut evm, ADOPTER, 3), U256::from(300 + 5));
    assert_eq!(code_hash(&mut evm, ADOPTER), template_hash());
}

#[test]
fn out_of_gas_boundaries_and_unpaid_cold_source_is_not_accessed() {
    // Child: PUSH20 (3) + SETCODEFROM (12200 cold, setting).
    for (gas, ok) in [(3 + 12_200 - 1, false), (3 + 12_200, true)] {
        let mut evm = new_evm(&[
            (ADOPTER, legacy(adopt_only(TEMPLATE))),
            (PARENT, legacy(with_stop(call(CALL, ADOPTER, gas, 0)))),
        ]);
        assert_success(&evm.transact_commit(call_tx(PARENT)).unwrap());
        assert_eq!(slot(&mut evm, PARENT, 0), U256::from(ok), "gas {gas}");
        let expected = if ok {
            template_hash()
        } else {
            legacy(adopt_only(TEMPLATE)).hash_slow()
        };
        assert_eq!(code_hash(&mut evm, ADOPTER), expected, "gas {gas}");
    }

    // Cold premium unpaid: the source must not be loaded at all.
    let mut evm = new_evm(&[
        (ADOPTER, legacy(adopt_only(TEMPLATE))),
        (
            PARENT,
            legacy(with_stop(call(CALL, ADOPTER, 3 + 3_100 - 1, 0))),
        ),
    ]);
    let out = evm.transact(call_tx(PARENT)).unwrap();
    assert_success(&out.result);
    assert!(!out.state.contains_key(&TEMPLATE));
}

#[test]
fn halts_in_static_system_and_foreign_code_frames() {
    // STATICCALL.
    let mut evm = new_evm(&[
        (ADOPTER, legacy(adopt_only(TEMPLATE))),
        (
            PARENT,
            legacy(with_stop(call(STATICCALL, ADOPTER, 100_000, 0))),
        ),
    ]);
    let out = evm.transact(call_tx(PARENT)).unwrap();
    assert_success(&out.result);
    assert!(
        !out.state.contains_key(&TEMPLATE),
        "halt precedes source access"
    );
    evm.commit(out.state);
    assert_eq!(slot(&mut evm, PARENT, 0), U256::ZERO);

    // System contract.
    let mut evm = evm_with(
        SpecId::PRAGUE,
        true,
        &[(BEACON_ROOTS, legacy(adopt_only(TEMPLATE)))],
    );
    let result = evm.transact_commit(call_tx(BEACON_ROOTS)).unwrap();
    assert!(matches!(
        result,
        ExecutionResult::Halt {
            reason: HaltReason::OpcodeNotFound,
            ..
        }
    ));

    // Library reached through DELEGATECALL: not the account's own code.
    let mut evm = new_evm(&[
        (LIBRARY, legacy(adopt_only(TEMPLATE))),
        (
            PARENT,
            legacy(with_stop(call(DELEGATECALL, LIBRARY, 100_000, 0))),
        ),
    ]);
    assert_success(&evm.transact_commit(call_tx(PARENT)).unwrap());
    assert_eq!(slot(&mut evm, PARENT, 0), U256::ZERO);
    assert_ne!(code_hash(&mut evm, PARENT), template_hash());
}

#[test]
fn delegated_eoa_adopts_through_its_delegate_code() {
    let mut evm = new_evm(&[
        (LIBRARY, legacy(adopt(TEMPLATE))),
        (EOA, Bytecode::new_eip7702(LIBRARY)),
    ]);
    assert_success(&evm.transact_commit(call_tx(EOA)).unwrap());
    assert_eq!(slot(&mut evm, EOA, 0), U256::from(1));
    assert_eq!(code_hash(&mut evm, EOA), template_hash());
    // A delegated account is not a valid source (code starts with 0xEF).
    let mut evm = evm_with(
        SpecId::PRAGUE,
        true,
        &[
            (LIBRARY, legacy(adopt(TEMPLATE))),
            (EOA, Bytecode::new_eip7702(LIBRARY)),
            (ADOPTER, legacy(adopt(EOA))),
        ],
    );
    assert_success(&evm.transact_commit(call_tx(ADOPTER)).unwrap());
    assert_eq!(slot(&mut evm, ADOPTER, 0), U256::ZERO);
}

#[test]
fn write_is_deferred_to_end_of_transaction() {
    // Adopt, then observe own EXTCODEHASH and run CODESIZE: still the old code.
    let mut code = adopt(TEMPLATE);
    code.pop(); // drop STOP
    code.extend([
        ADDRESS,
        EXTCODEHASH,
        PUSH1,
        1,
        SSTORE,
        CODESIZE,
        PUSH1,
        2,
        SSTORE,
        STOP,
    ]);
    let old = legacy(code.clone());
    let mut evm = new_evm(&[(ADOPTER, old.clone())]);
    assert_success(&evm.transact_commit(call_tx(ADOPTER)).unwrap());
    assert_eq!(slot(&mut evm, ADOPTER, 0), U256::from(1));
    assert_eq!(
        slot(&mut evm, ADOPTER, 1),
        U256::from_be_bytes(old.hash_slow().0)
    );
    assert_eq!(slot(&mut evm, ADOPTER, 2), U256::from(code.len()));
    assert_eq!(code_hash(&mut evm, ADOPTER), template_hash());

    // A later transaction executes the adopted code.
    let result = evm.transact_commit(call_tx(ADOPTER)).unwrap();
    let ExecutionResult::Success {
        output: Output::Call(bytes),
        ..
    } = result
    else {
        panic!("{result:?}")
    };
    assert_eq!(U256::from_be_slice(&bytes), U256::from(42));
}

#[test]
fn pending_code_reverts_with_frame() {
    // Adopter reverts after adopting.
    let mut reverting = adopt_only(TEMPLATE);
    reverting.pop();
    reverting.extend([PUSH1, 0, PUSH1, 0, REVERT]);
    let mut evm = new_evm(&[
        (ADOPTER, legacy(reverting.clone())),
        (PARENT, legacy(with_stop(call(CALL, ADOPTER, 100_000, 0)))),
    ]);
    assert_success(&evm.transact_commit(call_tx(PARENT)).unwrap());
    assert_eq!(code_hash(&mut evm, ADOPTER), legacy(reverting).hash_slow());

    // Adopter succeeds, top-level frame reverts.
    let mut parent = call(CALL, ADOPTER, 100_000, 0);
    parent.extend([PUSH1, 0, PUSH1, 0, REVERT]);
    let mut evm = new_evm(&[
        (ADOPTER, legacy(adopt_only(TEMPLATE))),
        (PARENT, legacy(parent)),
    ]);
    let result = evm.transact_commit(call_tx(PARENT)).unwrap();
    assert!(matches!(result, ExecutionResult::Revert { .. }));
    assert_eq!(
        code_hash(&mut evm, ADOPTER),
        legacy(adopt_only(TEMPLATE)).hash_slow()
    );
}

#[test]
fn source_created_in_current_transaction_is_invalid() {
    // CREATE(0, 22, 10) with initcode returning one zero byte, then SETCODEFROM(new).
    let initcode: [u8; 10] = [PUSH1, 0, PUSH1, 0, MSTORE8, PUSH1, 1, PUSH1, 0, RETURN];
    let mut code = vec![PUSH10];
    code.extend(initcode);
    code.extend([PUSH1, 0, MSTORE, PUSH1, 10, PUSH1, 22, PUSH1, 0, CREATE]);
    code.extend([SETCODEFROM, PUSH1, 0, SSTORE, STOP]);
    let mut evm = new_evm(&[(ADOPTER, legacy(code.clone()))]);
    assert_success(&evm.transact_commit(call_tx(ADOPTER)).unwrap());
    assert_eq!(slot(&mut evm, ADOPTER, 0), U256::ZERO);
    assert_eq!(code_hash(&mut evm, ADOPTER), legacy(code).hash_slow());
}

#[test]
fn initcode_adoption_installs_code_at_creation() {
    // Initcode: SSTORE(0, SETCODEFROM(TEMPLATE)); STOP — empty return data.
    let mut evm = new_evm(&[]);
    let result = evm
        .transact_commit(tx(TxKind::Create, adopt(TEMPLATE).into()))
        .unwrap();
    let ExecutionResult::Success {
        output: Output::Create(deployed, Some(created)),
        ..
    } = result
    else {
        panic!("{result:?}")
    };
    assert_eq!(deployed, Bytes::from(TEMPLATE_CODE.to_vec()));
    assert_eq!(code_hash(&mut evm, created), template_hash());
    assert_eq!(slot(&mut evm, created, 0), U256::from(1));
}

#[test]
fn initcode_adoption_with_return_data_halts() {
    // SETCODEFROM(TEMPLATE); RETURN(0, 1)
    let mut initcode = adopt_only(TEMPLATE);
    initcode.pop();
    initcode.extend([PUSH1, 1, PUSH1, 0, RETURN]);
    let mut evm = new_evm(&[]);
    let result = evm
        .transact_commit(tx(TxKind::Create, initcode.into()))
        .unwrap();
    assert!(result.is_halt(), "{result:?}");
}

#[test]
fn initcode_helper_through_delegatecall_halts() {
    // Initcode DELEGATECALLs a helper that executes SETCODEFROM: the helper halts.
    let mut initcode = call(DELEGATECALL, LIBRARY, 100_000, 0);
    initcode.push(STOP);
    let mut evm = new_evm(&[(LIBRARY, legacy(adopt_only(TEMPLATE)))]);
    let result = evm
        .transact_commit(tx(TxKind::Create, initcode.into()))
        .unwrap();
    let ExecutionResult::Success {
        output: Output::Create(_, Some(created)),
        ..
    } = result
    else {
        panic!("{result:?}")
    };
    assert_eq!(slot(&mut evm, created, 0), U256::ZERO);
    assert_eq!(code_hash(&mut evm, created), KECCAK_EMPTY);
}

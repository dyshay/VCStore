//! The rest of the host's network surface: what a title could reach the
//! network through, beyond Winsock and WinHTTP (`modules::net`), in the
//! host DLLs the host policy passes through, by import or looked up by name
//! (`GetProcAddress` on a host module answers with these too).
//!
//! The title runs offline, with no switch to let it out. Each call that
//! would reach the network fails as on a machine with no network, before
//! the host's code runs, and logs `network blocked: <api>` the first time:
//!
//! * `iphlpapi`: ARP and neighbour resolution, ICMP echo and DHCP renewals
//!   fail with `ERROR_NETWORK_UNREACHABLE`; the connectivity hint is "no
//!   network" and never changes.
//! * `crypt32`: certificate chains are built from the local caches only (no
//!   downloads of issuers, revocation lists or root updates); LDAP stores,
//!   other machines' system stores and time-stamp requests are refused.
//! * `dbghelp`: symbol search paths lose their symbol servers, URLs and
//!   shares; storing to a symbol server is refused.
//! * COM: no activation on another machine (DCOM), and no instance of the
//!   classes that make HTTP requests on their own (WinHTTP's and MSXML's
//!   request objects, BITS); WinRT's networking classes
//!   (`Windows.Networking.*`, `Windows.Web.*`) are not activated.
//! * `advapi32`: no connection to another machine's registry.
//!
//! DLLs a console does not have (WinINet, the DNS API, URL Moniker, ICMP's
//! own DLL, the certificate URL fetcher) are not passed through at all: an
//! import of them is a missing import and a load of them is refused.
//!
//! Not here: a process-wide wall. Windows has no documented way for a
//! program to refuse its own outbound connections without administrator
//! rights: firewall rules and filtering-platform filters need them, and an
//! AppContainer without network capabilities would mean running `vcstore`
//! inside one, with the title's folder, the run folders and the graphics
//! card granted to it. A second wall stays the user's: an outbound firewall
//! rule blocking `vcstore.exe`, added once as administrator. What `vcstore`
//! does at start-up is drop the symbol servers from the symbol path
//! variables ([`local_symbol_paths_only`]), for every `dbghelp` in the
//! process.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::{CStr, c_char, c_void};
use std::net::Ipv4Addr;
use std::sync::Mutex;

use windows_sys::Win32::Foundation::SetLastError;

use crate::modules::files::host;
use crate::modules::network_blocked;
use crate::{HleModule, hle_export};

const NO_ERROR: u32 = 0;
const ERROR_BAD_NETPATH: u32 = 53;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NETWORK_UNREACHABLE: u32 = 1231;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

type Handle = *mut c_void;
type Hresult = i32;

fn last_error(code: u32) {
    // SAFETY: no pointers.
    unsafe { SetLastError(code) };
}

fn narrow(text: *const c_char) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    (!text.is_null()).then(|| {
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    })
}

fn wide(text: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    (!text.is_null()).then(|| unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    })
}

fn nul_wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// The server a URL names (never its path or query, which may carry data).
fn server_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let server = rest.split(['/', '?', '#']).next().unwrap_or_default();
    server.rsplit_once('@').map_or(server, |(_, host)| host)
}

// iphlpapi.

/// `NL_NETWORK_CONNECTIVITY_HINT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectivityHint {
    pub level: i32,
    pub cost: i32,
    pub approaching_data_limit: u8,
    pub over_data_limit: u8,
    pub roaming: u8,
}

/// No network (`NetworkConnectivityLevelHintNone`), cost unknown.
const NO_NETWORK: ConnectivityHint = ConnectivityHint {
    level: 1,
    cost: 0,
    approaching_data_limit: 0,
    over_data_limit: 0,
    roaming: 0,
};

pub extern "system" fn SendARP(dest: u32, _source: u32, _mac: *mut c_void, _len: *mut u32) -> u32 {
    network_blocked("SendARP", &Ipv4Addr::from(dest.to_ne_bytes()).to_string());
    ERROR_NETWORK_UNREACHABLE
}

pub extern "system" fn ResolveIpNetEntry2(_row: *mut c_void, _source: *const c_void) -> u32 {
    network_blocked("ResolveIpNetEntry2", "neighbour");
    ERROR_NETWORK_UNREACHABLE
}

pub extern "system" fn ResolveNeighbor(
    _address: *const c_void,
    _phys: *mut c_void,
    _len: *mut u32,
) -> u32 {
    network_blocked("ResolveNeighbor", "neighbour");
    ERROR_NETWORK_UNREACHABLE
}

/// A DHCP renewal or release talks to the network's server (and would
/// change the PC's own address).
pub extern "system" fn IpRenewAddress(_adapter: *const c_void) -> u32 {
    network_blocked("IpRenewAddress", "DHCP");
    ERROR_NETWORK_UNREACHABLE
}

pub extern "system" fn IpReleaseAddress(_adapter: *const c_void) -> u32 {
    network_blocked("IpReleaseAddress", "DHCP");
    ERROR_NETWORK_UNREACHABLE
}

/// No echo reply: none are counted, as when the network is unreachable.
fn no_echo(api: &'static str, destination: String) -> u32 {
    network_blocked(api, &destination);
    last_error(ERROR_NETWORK_UNREACHABLE);
    0
}

pub extern "system" fn IcmpSendEcho(
    _icmp: Handle,
    dest: u32,
    _data: *const c_void,
    _size: u16,
    _options: *const c_void,
    _reply: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    no_echo(
        "IcmpSendEcho",
        Ipv4Addr::from(dest.to_ne_bytes()).to_string(),
    )
}

pub extern "system" fn IcmpSendEcho2(
    _icmp: Handle,
    _event: Handle,
    _apc: *const c_void,
    _apc_context: *const c_void,
    dest: u32,
    _data: *const c_void,
    _size: u16,
    _options: *const c_void,
    _reply: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    no_echo(
        "IcmpSendEcho2",
        Ipv4Addr::from(dest.to_ne_bytes()).to_string(),
    )
}

pub extern "system" fn IcmpSendEcho2Ex(
    _icmp: Handle,
    _event: Handle,
    _apc: *const c_void,
    _apc_context: *const c_void,
    _source: u32,
    dest: u32,
    _data: *const c_void,
    _size: u16,
    _options: *const c_void,
    _reply: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    no_echo(
        "IcmpSendEcho2Ex",
        Ipv4Addr::from(dest.to_ne_bytes()).to_string(),
    )
}

pub extern "system" fn Icmp6SendEcho2(
    _icmp: Handle,
    _event: Handle,
    _apc: *const c_void,
    _apc_context: *const c_void,
    _source: *const c_void,
    _dest: *const c_void,
    _data: *const c_void,
    _size: u16,
    _options: *const c_void,
    _reply: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    no_echo("Icmp6SendEcho2", "IPv6".into())
}

fn give_hint(hint: *mut ConnectivityHint) -> u32 {
    if hint.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: checked non-null; the title passes room for a hint.
    unsafe { hint.write(NO_NETWORK) };
    NO_ERROR
}

/// The machine has no network.
pub extern "system" fn GetNetworkConnectivityHint(hint: *mut ConnectivityHint) -> u32 {
    give_hint(hint)
}

/// See [`GetNetworkConnectivityHint`]: no interface has one either.
pub extern "system" fn GetNetworkConnectivityHintForInterface(
    _index: u32,
    hint: *mut ConnectivityHint,
) -> u32 {
    give_hint(hint)
}

type HintCallback = extern "system" fn(*mut c_void, ConnectivityHint);

/// What [`NotifyNetworkConnectivityHintChange`] hands out: the hint never
/// changes, so nothing is registered with the host.
static NOTIFICATION: u8 = 0;

/// Initial notifications still running, joined before a cancel returns (the
/// title may free the callback's context after it).
static INITIAL: Mutex<Vec<std::thread::JoinHandle<()>>> = Mutex::new(Vec::new());

/// The hint never changes; the initial notification (if asked) says "no
/// network", from another thread as the host's does.
pub extern "system" fn NotifyNetworkConnectivityHintChange(
    callback: Option<HintCallback>,
    context: *mut c_void,
    initial: u8,
    handle: *mut Handle,
) -> u32 {
    let Some(callback) = callback.filter(|_| !handle.is_null()) else {
        return ERROR_INVALID_PARAMETER;
    };
    // SAFETY: checked non-null; the title's output slot.
    unsafe { handle.write((&raw const NOTIFICATION).cast_mut().cast()) };
    if initial != 0 {
        let context = context as usize;
        let thread = std::thread::spawn(move || callback(context as *mut c_void, NO_NETWORK));
        INITIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(thread);
    }
    NO_ERROR
}

/// Ours ([`NotifyNetworkConnectivityHintChange`]) once its initial
/// notifications are done; any other goes to the host.
pub extern "system" fn CancelMibChangeNotify2(handle: Handle) -> u32 {
    if handle.cast_const() != (&raw const NOTIFICATION).cast() {
        return host!("iphlpapi.dll", "CancelMibChangeNotify2": extern "system" fn(Handle) -> u32)(
            handle,
        );
    }
    let me = std::thread::current().id();
    let pending = std::mem::take(&mut *INITIAL.lock().unwrap_or_else(|e| e.into_inner()));
    for thread in pending {
        // Not the callback's own thread, which cancels from inside it.
        if thread.thread().id() != me {
            let _ = thread.join();
        }
    }
    NO_ERROR
}

// crypt32.

const CERT_CHAIN_CACHE_ONLY_URL_RETRIEVAL: u32 = 0x4;
const CERT_CHAIN_DISABLE_AUTH_ROOT_AUTO_UPDATE: u32 = 0x100;
const CERT_CHAIN_REVOCATION_CHECK_CACHE_ONLY: u32 = 0x8000_0000;
const CERT_CHAIN_FIND_BY_ISSUER: u32 = 1;
const CERT_CHAIN_FIND_BY_ISSUER_CACHE_ONLY_URL_FLAG: u32 = 0x4;
const CERT_SYSTEM_STORE_RELOCATE_FLAG: u32 = 0x8000_0000;

/// A chain built from what the machine has: issuers, revocation lists and
/// root updates are never downloaded.
fn offline_chain_flags(flags: u32) -> u32 {
    flags
        | CERT_CHAIN_CACHE_ONLY_URL_RETRIEVAL
        | CERT_CHAIN_REVOCATION_CHECK_CACHE_ONLY
        | CERT_CHAIN_DISABLE_AUTH_ROOT_AUTO_UPDATE
}

pub extern "system" fn CertGetCertificateChain(
    engine: Handle,
    cert: *const c_void,
    time: *const c_void,
    store: Handle,
    para: *const c_void,
    flags: u32,
    reserved: *mut c_void,
    chain: *mut *const c_void,
) -> i32 {
    if flags & CERT_CHAIN_CACHE_ONLY_URL_RETRIEVAL == 0 {
        network_blocked("CertGetCertificateChain", "URL retrieval (cache only)");
    }
    host!("crypt32.dll", "CertGetCertificateChain": extern "system" fn(Handle, *const c_void, *const c_void, Handle, *const c_void, u32, *mut c_void, *mut *const c_void) -> i32)(
        engine,
        cert,
        time,
        store,
        para,
        offline_chain_flags(flags),
        reserved,
        chain,
    )
}

/// Chains found by issuer are built as [`CertGetCertificateChain`] builds
/// them: from the cache.
pub extern "system" fn CertFindChainInStore(
    store: Handle,
    encoding: u32,
    flags: u32,
    find_type: u32,
    find: *const c_void,
    previous: *const c_void,
) -> *const c_void {
    let flags = if find_type == CERT_CHAIN_FIND_BY_ISSUER {
        if flags & CERT_CHAIN_FIND_BY_ISSUER_CACHE_ONLY_URL_FLAG == 0 {
            network_blocked("CertFindChainInStore", "URL retrieval (cache only)");
        }
        flags | CERT_CHAIN_FIND_BY_ISSUER_CACHE_ONLY_URL_FLAG
    } else {
        flags
    };
    host!("crypt32.dll", "CertFindChainInStore": extern "system" fn(Handle, u32, u32, u32, *const c_void, *const c_void) -> *const c_void)(
        store, encoding, flags, find_type, find, previous,
    )
}

/// Where a certificate store would be opened from, when not this machine:
/// an LDAP directory, or another computer's system store
/// (`\\computer\store`).
fn remote_store(provider: *const c_char, flags: u32, para: *const c_void) -> Option<String> {
    let starts_remote = |name: Option<String>| name.filter(|n| n.starts_with(r"\\"));
    let system_store = flags & CERT_SYSTEM_STORE_RELOCATE_FLAG == 0;
    match provider as usize {
        16 => Some("LDAP".into()),
        // The ANSI system stores, then the wide ones and the physical store.
        9 | 12 if system_store => starts_remote(narrow(para.cast())),
        10 | 13 | 14 if system_store => starts_remote(wide(para.cast())),
        0..0x1_0000 => None,
        _ => {
            let name = narrow(provider)?.to_ascii_lowercase();
            match name.as_str() {
                "ldap" => Some("LDAP".into()),
                "system" | "systemregistry" | "physical" if system_store => {
                    starts_remote(wide(para.cast()))
                }
                _ => None,
            }
        }
    }
}

pub extern "system" fn CertOpenStore(
    provider: *const c_char,
    encoding: u32,
    crypt_provider: usize,
    flags: u32,
    para: *const c_void,
) -> Handle {
    if let Some(remote) = remote_store(provider, flags, para) {
        network_blocked("CertOpenStore", &remote);
        last_error(ERROR_BAD_NETPATH);
        return std::ptr::null_mut();
    }
    host!("crypt32.dll", "CertOpenStore": extern "system" fn(*const c_char, u32, usize, u32, *const c_void) -> Handle)(
        provider,
        encoding,
        crypt_provider,
        flags,
        para,
    )
}

/// A time-stamp is asked of a server over HTTP: unreachable.
pub extern "system" fn CryptRetrieveTimeStamp(
    url: *const u16,
    _flags: u32,
    _timeout: u32,
    _hash: *const c_char,
    _para: *const c_void,
    _data: *const u8,
    _len: u32,
    context: *mut *mut c_void,
    signer: *mut *const c_void,
    store: *mut Handle,
) -> i32 {
    network_blocked(
        "CryptRetrieveTimeStamp",
        server_of(&wide(url).unwrap_or_default()),
    );
    for out in [context.cast::<*mut c_void>(), signer.cast(), store.cast()] {
        if !out.is_null() {
            // SAFETY: a non-null output slot of the caller's.
            unsafe { out.write(std::ptr::null_mut()) };
        }
    }
    last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    0
}

// dbghelp.

/// Whether one element of a symbol search path reaches the network: a
/// symbol server (`srv*`, `symsrv*`), a URL, or a share (also as a
/// downstream store or cache: `cache*\\server\share`).
fn reaches_network(element: &str) -> bool {
    let e = element.trim().to_ascii_lowercase();
    e.starts_with("srv*")
        || e.starts_with("symsrv*")
        || e.contains("://")
        || e.starts_with(r"\\")
        || e.starts_with("//")
        || e.contains(r"*\\")
        || e.contains("*//")
}

/// A symbol search path (`;`-separated) without what [`reaches_network`];
/// `None` when nothing had to go.
pub fn local_symbol_path(path: &str) -> Option<String> {
    let elements: Vec<&str> = path.split(';').collect();
    if !elements.iter().any(|e| reaches_network(e)) {
        return None;
    }
    let kept: Vec<&str> = elements
        .into_iter()
        .filter(|e| !reaches_network(e))
        .collect();
    Some(kept.join(";"))
}

/// Symbol paths taken from the environment, which `dbghelp` reads when it
/// is given none.
const SYMBOL_PATH_VARIABLES: [&str; 2] = ["_NT_SYMBOL_PATH", "_NT_ALT_SYMBOL_PATH"];

/// Drops the symbol servers, URLs and shares from this process's symbol
/// path variables, so no `dbghelp` in it (the title's, or the host DLLs'
/// own) downloads symbols. Run at start-up, before the title loads; returns
/// the variables it changed, for the log.
///
/// # Safety
///
/// Changes the environment: no other thread may read or write it meanwhile
/// (call it before any thread starts).
pub unsafe fn local_symbol_paths_only() -> Vec<&'static str> {
    let mut changed = Vec::new();
    for name in SYMBOL_PATH_VARIABLES {
        let Some(local) = std::env::var(name).ok().and_then(|v| local_symbol_path(&v)) else {
            continue;
        };
        // SAFETY: the caller's promise: no other thread uses the environment.
        unsafe { std::env::set_var(name, local) };
        changed.push(name);
    }
    changed
}

/// The search path to give the host for the title's `path`: its local part,
/// or for none, the environment's local part (`dbghelp`'s own default: the
/// current folder, then the variables); `None` keeps the title's.
fn search_path(api: &'static str, path: Option<String>) -> Option<Vec<u16>> {
    let local = match path {
        Some(path) => local_symbol_path(&path),
        None => {
            let variables: Vec<String> = SYMBOL_PATH_VARIABLES
                .iter()
                .filter_map(|name| std::env::var(name).ok())
                .collect();
            let all = std::iter::once(".".to_owned())
                .chain(variables)
                .collect::<Vec<_>>()
                .join(";");
            local_symbol_path(&all)
        }
    }?;
    network_blocked(api, "symbol server");
    Some(nul_wide(&local))
}

pub extern "system" fn SymInitializeW(process: Handle, path: *const u16, invade: i32) -> i32 {
    let local = search_path("SymInitialize", wide(path));
    let path = local.as_ref().map_or(path, |p| p.as_ptr());
    host!("dbghelp.dll", "SymInitializeW": extern "system" fn(Handle, *const u16, i32) -> i32)(
        process, path, invade,
    )
}

/// See [`SymInitializeW`] (the host's wide twin takes the path).
pub extern "system" fn SymInitialize(process: Handle, path: *const c_char, invade: i32) -> i32 {
    match search_path("SymInitialize", narrow(path)) {
        Some(local) => SymInitializeW(process, local.as_ptr(), invade),
        None => {
            host!("dbghelp.dll", "SymInitialize": extern "system" fn(Handle, *const c_char, i32) -> i32)(
                process, path, invade,
            )
        }
    }
}

pub extern "system" fn SymSetSearchPathW(process: Handle, path: *const u16) -> i32 {
    let local = search_path("SymSetSearchPath", wide(path));
    let path = local.as_ref().map_or(path, |p| p.as_ptr());
    host!("dbghelp.dll", "SymSetSearchPathW": extern "system" fn(Handle, *const u16) -> i32)(
        process, path,
    )
}

/// See [`SymSetSearchPathW`].
pub extern "system" fn SymSetSearchPath(process: Handle, path: *const c_char) -> i32 {
    match search_path("SymSetSearchPath", narrow(path)) {
        Some(local) => SymSetSearchPathW(process, local.as_ptr()),
        None => {
            host!("dbghelp.dll", "SymSetSearchPath": extern "system" fn(Handle, *const c_char) -> i32)(
                process, path,
            )
        }
    }
}

/// Storing a file in a symbol store on a server or share is refused; a
/// local store is the host's.
pub extern "system" fn SymSrvStoreFileW(
    process: Handle,
    store: *const u16,
    file: *const u16,
    flags: u32,
) -> *const u16 {
    if let Some(store_path) = wide(store).filter(|s| s.split(';').any(reaches_network)) {
        network_blocked("SymSrvStoreFile", server_of(&store_path));
        last_error(ERROR_BAD_NETPATH);
        return std::ptr::null();
    }
    host!("dbghelp.dll", "SymSrvStoreFileW": extern "system" fn(Handle, *const u16, *const u16, u32) -> *const u16)(
        process, store, file, flags,
    )
}

// advapi32.

/// Another machine's registry is reached over the network; a null or empty
/// name is this machine's, the host's to open.
fn remote_registry(api: &'static str, machine: Option<String>) -> bool {
    match machine.filter(|m| !m.is_empty()) {
        Some(machine) => {
            network_blocked(api, machine.trim_start_matches('\\'));
            true
        }
        None => false,
    }
}

pub extern "system" fn RegConnectRegistryW(
    machine: *const u16,
    key: Handle,
    out: *mut Handle,
) -> i32 {
    if remote_registry("RegConnectRegistry", wide(machine)) {
        return ERROR_BAD_NETPATH as i32;
    }
    host!("advapi32.dll", "RegConnectRegistryW": extern "system" fn(*const u16, Handle, *mut Handle) -> i32)(
        machine, key, out,
    )
}

pub extern "system" fn RegConnectRegistryA(
    machine: *const c_char,
    key: Handle,
    out: *mut Handle,
) -> i32 {
    if remote_registry("RegConnectRegistry", narrow(machine)) {
        return ERROR_BAD_NETPATH as i32;
    }
    host!("advapi32.dll", "RegConnectRegistryA": extern "system" fn(*const c_char, Handle, *mut Handle) -> i32)(
        machine, key, out,
    )
}

pub extern "system" fn RegConnectRegistryExW(
    machine: *const u16,
    key: Handle,
    flags: u32,
    out: *mut Handle,
) -> i32 {
    if remote_registry("RegConnectRegistryEx", wide(machine)) {
        return ERROR_BAD_NETPATH as i32;
    }
    host!("advapi32.dll", "RegConnectRegistryExW": extern "system" fn(*const u16, Handle, u32, *mut Handle) -> i32)(
        machine, key, flags, out,
    )
}

pub extern "system" fn RegConnectRegistryExA(
    machine: *const c_char,
    key: Handle,
    flags: u32,
    out: *mut Handle,
) -> i32 {
    if remote_registry("RegConnectRegistryEx", narrow(machine)) {
        return ERROR_BAD_NETPATH as i32;
    }
    host!("advapi32.dll", "RegConnectRegistryExA": extern "system" fn(*const c_char, Handle, u32, *mut Handle) -> i32)(
        machine, key, flags, out,
    )
}

// COM and WinRT.

/// `CLSCTX_REMOTE_SERVER`: activation on another machine.
const CLSCTX_REMOTE_SERVER: u32 = 0x10;
/// `REGDB_E_CLASSNOTREG`.
const CLASS_NOT_REGISTERED: Hresult = 0x8004_0154_u32 as i32;
/// `HRESULT_FROM_WIN32(RPC_S_SERVER_UNAVAILABLE)`: what DCOM says when the
/// server cannot be reached.
const SERVER_UNAVAILABLE: Hresult = 0x8007_06BA_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`.
const NETWORK_UNREACHABLE: Hresult = 0x8007_04CF_u32 as i32;

/// Classes that make HTTP requests themselves, inside the process (past
/// `modules::net`) or in a service: WinHTTP's request object, MSXML's
/// (client, server and free-threaded) request objects, and BITS.
const HTTP_CLASSES: [(&str, &str); 10] = [
    (
        "{2087c2f4-2cef-4953-a8ab-66779b670495}",
        "WinHttp.WinHttpRequest",
    ),
    ("{F6D90F16-9C73-11D3-B32E-00C04F990BB4}", "Msxml2.XMLHTTP"),
    (
        "{F5078F35-C551-11D3-89B9-0000F81FE221}",
        "Msxml2.XMLHTTP.3.0",
    ),
    (
        "{88d96a0a-f192-11d4-a65f-0040963251e5}",
        "Msxml2.XMLHTTP.6.0",
    ),
    (
        "{88d96a09-f192-11d4-a65f-0040963251e5}",
        "FreeThreadedXMLHTTP60",
    ),
    (
        "{AFBA6B42-5692-48EA-8141-DC517DCF0EF1}",
        "Msxml2.ServerXMLHTTP",
    ),
    (
        "{AFB40FFD-B609-40A3-9828-F88BBE11E4E3}",
        "Msxml2.ServerXMLHTTP.3.0",
    ),
    (
        "{88d96a0b-f192-11d4-a65f-0040963251e5}",
        "Msxml2.ServerXMLHTTP.6.0",
    ),
    (
        "{ED8C108E-4349-11D2-91A4-00C04F7969E8}",
        "Microsoft.XMLHTTP",
    ),
    ("{4991d34b-80a1-4291-83b6-3328366b9097}", "BITS"),
];

/// A GUID's 16 bytes in memory, from its `{8-4-4-4-12}` text.
fn guid_bytes(text: &str) -> Option<[u8; 16]> {
    let hex: String = text.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if hex.len() != 32 {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok();
    let mut out = [0u8; 16];
    for (i, b) in out.iter_mut().enumerate() {
        *b = byte(i)?;
    }
    // The first three fields are little-endian in memory.
    out[..4].reverse();
    out[4..6].reverse();
    out[6..8].reverse();
    Some(out)
}

/// The HTTP class `clsid` points to, if it is one.
fn http_class(clsid: *const [u8; 16]) -> Option<&'static str> {
    if clsid.is_null() {
        return None;
    }
    // SAFETY: the title passes a CLSID.
    let clsid = unsafe { clsid.read_unaligned() };
    HTTP_CLASSES
        .iter()
        .find(|(text, _)| guid_bytes(text) == Some(clsid))
        .map(|(_, name)| *name)
}

/// `COSERVERINFO`: reserved, then the machine's name.
#[repr(C)]
pub struct ServerInfo {
    reserved: u32,
    name: *const u16,
    auth: *const c_void,
    reserved2: u32,
}

/// The other machine `server` names, if any.
fn other_machine(server: *const ServerInfo) -> Option<String> {
    if server.is_null() {
        return None;
    }
    // SAFETY: the title passes a `COSERVERINFO`.
    wide(unsafe { (*server).name }).filter(|n| !n.is_empty())
}

/// Why an activation must not happen, as the HRESULT to fail it with.
fn refused_activation(
    api: &'static str,
    clsid: *const [u8; 16],
    context: u32,
    server: *const ServerInfo,
) -> Option<Hresult> {
    if let Some(machine) = other_machine(server) {
        network_blocked(api, &machine);
        return Some(SERVER_UNAVAILABLE);
    }
    if context & !CLSCTX_REMOTE_SERVER == 0 && context != 0 {
        network_blocked(api, "remote server");
        return Some(SERVER_UNAVAILABLE);
    }
    if let Some(class) = http_class(clsid) {
        network_blocked(api, class);
        return Some(CLASS_NOT_REGISTERED);
    }
    None
}

fn clear(out: *mut *mut c_void) {
    if !out.is_null() {
        // SAFETY: a non-null output slot of the caller's.
        unsafe { out.write(std::ptr::null_mut()) };
    }
}

/// Never on another machine (the remote context is dropped), never an HTTP
/// class ([`HTTP_CLASSES`]); the rest is the host's.
pub extern "system" fn CoCreateInstance(
    clsid: *const [u8; 16],
    outer: *mut c_void,
    context: u32,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> Hresult {
    if let Some(hr) = refused_activation("CoCreateInstance", clsid, context, std::ptr::null()) {
        clear(out);
        return hr;
    }
    host!("ole32.dll", "CoCreateInstance": extern "system" fn(*const [u8; 16], *mut c_void, u32, *const c_void, *mut *mut c_void) -> Hresult)(
        clsid,
        outer,
        context & !CLSCTX_REMOTE_SERVER,
        iid,
        out,
    )
}

/// `MULTI_QI`.
#[repr(C)]
pub struct MultiQi {
    iid: *const c_void,
    object: *mut c_void,
    hr: Hresult,
}

/// See [`CoCreateInstance`]; no server name either (DCOM).
pub extern "system" fn CoCreateInstanceEx(
    clsid: *const [u8; 16],
    outer: *mut c_void,
    context: u32,
    server: *const ServerInfo,
    count: u32,
    results: *mut MultiQi,
) -> Hresult {
    if let Some(hr) = refused_activation("CoCreateInstanceEx", clsid, context, server) {
        if !results.is_null() {
            for i in 0..count as usize {
                // SAFETY: the title passes `count` results.
                unsafe {
                    let r = results.add(i);
                    (*r).object = std::ptr::null_mut();
                    (*r).hr = hr;
                }
            }
        }
        return hr;
    }
    host!("ole32.dll", "CoCreateInstanceEx": extern "system" fn(*const [u8; 16], *mut c_void, u32, *const ServerInfo, u32, *mut MultiQi) -> Hresult)(
        clsid,
        outer,
        context & !CLSCTX_REMOTE_SERVER,
        server,
        count,
        results,
    )
}

/// See [`CoCreateInstanceEx`].
pub extern "system" fn CoGetClassObject(
    clsid: *const [u8; 16],
    context: u32,
    server: *const ServerInfo,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> Hresult {
    if let Some(hr) = refused_activation("CoGetClassObject", clsid, context, server) {
        clear(out);
        return hr;
    }
    host!("ole32.dll", "CoGetClassObject": extern "system" fn(*const [u8; 16], u32, *const ServerInfo, *const c_void, *mut *mut c_void) -> Hresult)(
        clsid,
        context & !CLSCTX_REMOTE_SERVER,
        server,
        iid,
        out,
    )
}

/// WinRT's networking namespaces: sockets, HTTP, background transfers,
/// connectivity.
fn networking_class(class: *mut c_void) -> Option<String> {
    if class.is_null() {
        return None;
    }
    let raw = host!("combase.dll", "WindowsGetStringRawBuffer": extern "system" fn(*mut c_void, *mut u32) -> *const u16);
    let name = wide(raw(class, std::ptr::null_mut()))?;
    (name.starts_with("Windows.Networking.") || name.starts_with("Windows.Web.")).then_some(name)
}

pub extern "system" fn RoGetActivationFactory(
    class: *mut c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> Hresult {
    if let Some(name) = networking_class(class) {
        network_blocked("RoGetActivationFactory", &name);
        clear(out);
        return NETWORK_UNREACHABLE;
    }
    host!("combase.dll", "RoGetActivationFactory": extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> Hresult)(
        class, iid, out,
    )
}

pub extern "system" fn RoActivateInstance(class: *mut c_void, out: *mut *mut c_void) -> Hresult {
    if let Some(name) = networking_class(class) {
        network_blocked("RoActivateInstance", &name);
        clear(out);
        return NETWORK_UNREACHABLE;
    }
    host!("combase.dll", "RoActivateInstance": extern "system" fn(*mut c_void, *mut *mut c_void) -> Hresult)(
        class, out,
    )
}

pub(crate) fn modules() -> [HleModule; 6] {
    [
        HleModule {
            name: "offline-iphlpapi",
            dlls: &["iphlpapi.dll"],
            exports: vec![
                hle_export!(SendARP),
                hle_export!(ResolveIpNetEntry2),
                hle_export!(ResolveNeighbor),
                hle_export!(IpRenewAddress),
                hle_export!(IpReleaseAddress),
                hle_export!(IcmpSendEcho),
                hle_export!(IcmpSendEcho2),
                hle_export!(IcmpSendEcho2Ex),
                hle_export!(Icmp6SendEcho2),
                hle_export!(GetNetworkConnectivityHint),
                hle_export!(GetNetworkConnectivityHintForInterface),
                hle_export!(NotifyNetworkConnectivityHintChange),
                hle_export!(CancelMibChangeNotify2),
            ],
        },
        HleModule {
            name: "offline-crypt32",
            dlls: &["crypt32.dll"],
            exports: vec![
                hle_export!(CertGetCertificateChain),
                hle_export!(CertFindChainInStore),
                hle_export!(CertOpenStore),
                hle_export!(CryptRetrieveTimeStamp),
            ],
        },
        HleModule {
            name: "offline-dbghelp",
            dlls: &["dbghelp.dll"],
            exports: vec![
                hle_export!(SymInitialize),
                hle_export!(SymInitializeW),
                hle_export!(SymSetSearchPath),
                hle_export!(SymSetSearchPathW),
                hle_export!(SymSrvStoreFileW),
            ],
        },
        HleModule {
            name: "offline-advapi32",
            dlls: &["advapi32.dll"],
            exports: vec![
                hle_export!(RegConnectRegistryA),
                hle_export!(RegConnectRegistryW),
                hle_export!(RegConnectRegistryExA),
                hle_export!(RegConnectRegistryExW),
            ],
        },
        HleModule {
            name: "offline-com",
            dlls: &["ole32.dll", "api-ms-win-core-com-*"],
            exports: vec![
                hle_export!(CoCreateInstance),
                hle_export!(CoCreateInstanceEx),
                hle_export!(CoGetClassObject),
            ],
        },
        HleModule {
            name: "offline-winrt",
            dlls: &["api-ms-win-core-winrt-l1-*"],
            exports: vec![
                hle_export!(RoGetActivationFactory),
                hle_export!(RoActivateInstance),
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::time::Duration;

    use vcs_loader::{ImportResolver, Provenance, Resolution};
    use vcs_pe::ImportSymbol;

    use super::*;
    use crate::HleResolver;
    use crate::modules::{kernel, net, xcurl};

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    fn get_last_error() -> u32 {
        // SAFETY: no arguments.
        unsafe { windows_sys::Win32::Foundation::GetLastError() }
    }

    fn dangling() -> *mut c_void {
        std::ptr::dangling_mut()
    }

    /// `IUnknown`'s IID, the interface every call below asks for.
    fn iunknown() -> [u8; 16] {
        guid_bytes("{00000000-0000-0000-C000-000000000046}").unwrap()
    }

    /// Every network entry point we answer, imported as a title imports it
    /// (by name or ordinal, from each DLL or API set it is served for),
    /// binds to our stub, never to the host's own.
    #[test]
    fn every_network_import_binds_to_its_stub() {
        let resolver = HleResolver::default();
        let all: Vec<HleModule> = modules()
            .into_iter()
            .chain([net::module(), xcurl::module()])
            .collect();
        let mut checked = 0;
        for module in &all {
            for pattern in module.dlls {
                let dll = match pattern.strip_suffix('*') {
                    Some(prefix) if prefix.ends_with("l1-") => format!("{prefix}1-0.dll"),
                    Some(prefix) => format!("{prefix}l1-1-0.dll"),
                    None => pattern.to_string(),
                };
                for export in &module.exports {
                    let symbol = match export.name.strip_prefix('#') {
                        Some(n) => ImportSymbol::Ordinal(n.parse().unwrap()),
                        None => name(export.name),
                    };
                    assert_eq!(
                        resolver.resolve(&dll, &symbol),
                        Resolution::Found {
                            address: export.address,
                            provenance: Provenance::Hle
                        },
                        "{dll}!{}",
                        export.name
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 100, "{checked}");
    }

    /// Network DLLs a console does not have are never the host's: an import
    /// of them is a missing import (the loader's reporting stub), a load of
    /// them is refused.
    #[test]
    fn network_dlls_the_console_lacks_are_never_bound() {
        let resolver = HleResolver::default();
        for (dll, call) in [
            ("wininet.dll", "InternetOpenW"),
            ("wininet.dll", "InternetConnectW"),
            ("wininet.dll", "InternetOpenUrlW"),
            ("wininet.dll", "HttpSendRequestW"),
            ("dnsapi.dll", "DnsQuery_W"),
            ("dnsapi.dll", "DnsQueryEx"),
            ("dnsapi.dll", "DnsServiceBrowse"),
            ("urlmon.dll", "URLDownloadToFileW"),
            ("icmp.dll", "IcmpSendEcho"),
            ("cryptnet.dll", "CryptRetrieveObjectByUrlW"),
            ("mswsock.dll", "TransmitFile"),
            ("websocket.dll", "WebSocketSend"),
        ] {
            assert_eq!(resolver.classify(dll, &name(call)), None, "{dll}!{call}");
        }
        for dll in [
            "wininet.dll",
            "dnsapi.dll",
            "urlmon.dll",
            "icmp.dll",
            "cryptnet.dll",
        ] {
            let text = CString::new(dll).unwrap();
            assert!(
                kernel::LoadLibraryA(text.as_ptr().cast()).is_null(),
                "{dll}"
            );
        }
    }

    /// A title that loads a host DLL and looks a function up by name gets
    /// the same stub as an import (API sets included).
    #[test]
    fn functions_looked_up_by_name_are_the_stubs_too() {
        for (dll, call, ours) in [
            ("iphlpapi.dll", "SendARP", SendARP as *const () as usize),
            (
                "iphlpapi.dll",
                "IcmpSendEcho",
                IcmpSendEcho as *const () as usize,
            ),
            (
                "winhttp.dll",
                "WinHttpConnect",
                net::WinHttpConnect as *const () as usize,
            ),
            (
                "winhttp.dll",
                "WinHttpSendRequest",
                net::WinHttpSendRequest as *const () as usize,
            ),
            ("ws2_32.dll", "connect", net::connect as *const () as usize),
            (
                "crypt32.dll",
                "CertOpenStore",
                CertOpenStore as *const () as usize,
            ),
            (
                "dbghelp.dll",
                "SymInitializeW",
                SymInitializeW as *const () as usize,
            ),
            (
                "advapi32.dll",
                "RegConnectRegistryW",
                RegConnectRegistryW as *const () as usize,
            ),
            (
                "ole32.dll",
                "CoCreateInstanceEx",
                CoCreateInstanceEx as *const () as usize,
            ),
            (
                "api-ms-win-core-com-l1-1-0.dll",
                "CoCreateInstance",
                CoCreateInstance as *const () as usize,
            ),
            (
                "api-ms-win-core-winrt-l1-1-0.dll",
                "RoActivateInstance",
                RoActivateInstance as *const () as usize,
            ),
        ] {
            let library = CString::new(dll).unwrap();
            let module = kernel::LoadLibraryA(library.as_ptr().cast());
            assert!(!module.is_null(), "{dll}");
            let symbol = CString::new(call).unwrap();
            let found = kernel::GetProcAddress(module, symbol.as_ptr().cast());
            assert_eq!(found as usize, ours, "{dll}!{call}");
        }
    }

    static HEARD: Mutex<Vec<(usize, ConnectivityHint)>> = Mutex::new(Vec::new());

    extern "system" fn heard(context: *mut c_void, hint: ConnectivityHint) {
        HEARD.lock().unwrap().push((context as usize, hint));
    }

    #[test]
    fn the_machine_has_no_network() {
        let null = std::ptr::null_mut();
        let away = u32::from_ne_bytes([192, 0, 2, 1]);
        assert_eq!(
            SendARP(away, 0, null, null.cast()),
            ERROR_NETWORK_UNREACHABLE
        );
        assert_eq!(ResolveIpNetEntry2(null, null), ERROR_NETWORK_UNREACHABLE);
        assert_eq!(
            ResolveNeighbor(null, null, null.cast()),
            ERROR_NETWORK_UNREACHABLE
        );
        assert_eq!(IpRenewAddress(null), ERROR_NETWORK_UNREACHABLE);
        assert_eq!(IpReleaseAddress(null), ERROR_NETWORK_UNREACHABLE);
        assert_eq!(IcmpSendEcho(null, away, null, 0, null, null, 0, 1000), 0);
        assert_eq!(get_last_error(), ERROR_NETWORK_UNREACHABLE);
        assert_eq!(
            IcmpSendEcho2(null, null, null, null, away, null, 0, null, null, 0, 1000),
            0
        );
        assert_eq!(
            IcmpSendEcho2Ex(
                null, null, null, null, 0, away, null, 0, null, null, 0, 1000
            ),
            0
        );
        assert_eq!(
            Icmp6SendEcho2(
                null, null, null, null, null, null, null, 0, null, null, 0, 1000
            ),
            0
        );
        assert_eq!(get_last_error(), ERROR_NETWORK_UNREACHABLE);

        let online = ConnectivityHint {
            level: 3,
            ..NO_NETWORK
        };
        let mut hint = online;
        assert_eq!(GetNetworkConnectivityHint(&mut hint), NO_ERROR);
        assert_eq!(hint, NO_NETWORK);
        let mut hint = online;
        assert_eq!(
            GetNetworkConnectivityHintForInterface(1, &mut hint),
            NO_ERROR
        );
        assert_eq!(hint, NO_NETWORK);
        assert_eq!(
            GetNetworkConnectivityHint(std::ptr::null_mut()),
            ERROR_INVALID_PARAMETER
        );

        // Registered: the initial notification says "no network"; a cancel
        // returns once it has been heard.
        let mut handle = null;
        assert_eq!(
            NotifyNetworkConnectivityHintChange(Some(heard), 0x1234 as *mut c_void, 1, &mut handle),
            NO_ERROR
        );
        assert!(!handle.is_null());
        assert_eq!(CancelMibChangeNotify2(handle), NO_ERROR);
        assert_eq!(*HEARD.lock().unwrap(), [(0x1234, NO_NETWORK)]);
    }

    #[test]
    fn certificates_stay_on_the_machine() {
        let null = std::ptr::null_mut();
        let ldap = nul_wide("ldap://directory.invalid/cn=x");
        assert!(CertOpenStore(16 as *const c_char, 0, 0, 0, ldap.as_ptr().cast()).is_null());
        assert_eq!(get_last_error(), ERROR_BAD_NETPATH);
        assert!(CertOpenStore(c"Ldap".as_ptr(), 0, 0, 0, ldap.as_ptr().cast()).is_null());
        const CURRENT_USER: u32 = 1 << 16;
        const LOCAL_MACHINE: u32 = 2 << 16;
        let remote = nul_wide(r"\\pc.invalid\My");
        assert!(
            CertOpenStore(
                10 as *const c_char,
                0,
                0,
                LOCAL_MACHINE,
                remote.as_ptr().cast()
            )
            .is_null()
        );
        assert!(
            CertOpenStore(
                c"System".as_ptr(),
                0,
                0,
                LOCAL_MACHINE,
                remote.as_ptr().cast()
            )
            .is_null()
        );
        let remote_ansi = c"\\\\pc.invalid\\My";
        assert!(
            CertOpenStore(
                9 as *const c_char,
                0,
                0,
                LOCAL_MACHINE,
                remote_ansi.as_ptr().cast()
            )
            .is_null()
        );
        // This machine's own store is the host's.
        let mine = nul_wide("My");
        let store = CertOpenStore(
            10 as *const c_char,
            0,
            0,
            CURRENT_USER,
            mine.as_ptr().cast(),
        );
        assert!(!store.is_null(), "error {}", get_last_error());
        host!("crypt32.dll", "CertCloseStore": extern "system" fn(Handle, u32) -> i32)(store, 0);

        let (mut context, mut signer, mut certificates) =
            (dangling(), dangling().cast_const(), dangling());
        let url = nul_wide("http://timestamp.invalid/tsa?token=x");
        let given = CryptRetrieveTimeStamp(
            url.as_ptr(),
            0,
            0,
            std::ptr::null(),
            null,
            std::ptr::null(),
            0,
            &mut context,
            &mut signer,
            &mut certificates,
        );
        assert_eq!(given, 0);
        assert_eq!(get_last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert!(context.is_null() && signer.is_null() && certificates.is_null());

        let flags = offline_chain_flags(0);
        for flag in [
            CERT_CHAIN_CACHE_ONLY_URL_RETRIEVAL,
            CERT_CHAIN_REVOCATION_CHECK_CACHE_ONLY,
            CERT_CHAIN_DISABLE_AUTH_ROOT_AUTO_UPDATE,
        ] {
            assert_eq!(flags & flag, flag);
        }
        assert_eq!(
            server_of("https://user@host.invalid:443/a?b"),
            "host.invalid:443"
        );
    }

    #[test]
    fn symbol_paths_lose_their_servers() {
        assert_eq!(local_symbol_path(r"C:\sym;.\pdb"), None);
        assert_eq!(
            local_symbol_path(r"srv*C:\cache*https://symbols.invalid/s;C:\sym").as_deref(),
            Some(r"C:\sym")
        );
        assert_eq!(
            local_symbol_path(r"cache*\\server\share;.;SRV*https://x.invalid").as_deref(),
            Some(".")
        );
        assert_eq!(local_symbol_path(r"\\server\symbols").as_deref(), Some(""));
        assert_eq!(
            local_symbol_path(r"symsrv*symsrv.dll*C:\x*http://y.invalid").as_deref(),
            Some("")
        );

        // The host's dbghelp keeps the local part only.
        let process = 0x5eed as Handle;
        let path = nul_wide(r"srv*C:\c*https://symbols.invalid/s;C:\local");
        assert_ne!(SymInitializeW(process, path.as_ptr(), 0), 0);
        let get = host!("dbghelp.dll", "SymGetSearchPathW": extern "system" fn(Handle, *mut u16, u32) -> i32);
        let read = || {
            let mut text = [0u16; 512];
            assert_ne!(get(process, text.as_mut_ptr(), 512), 0);
            let len = text.iter().position(|&c| c == 0).unwrap();
            String::from_utf16_lossy(&text[..len])
        };
        assert_eq!(read(), r"C:\local");
        assert_ne!(
            SymSetSearchPath(process, c"https://symbols.invalid;D:\\y".as_ptr()),
            0
        );
        assert_eq!(read(), r"D:\y");
        let store = nul_wide(r"srv*\\server.invalid\store");
        let file = nul_wide(r"C:\missing.pdb");
        assert!(SymSrvStoreFileW(process, store.as_ptr(), file.as_ptr(), 0).is_null());
        assert_eq!(get_last_error(), ERROR_BAD_NETPATH);
        host!("dbghelp.dll", "SymCleanup": extern "system" fn(Handle) -> i32)(process);
    }

    #[test]
    fn no_registry_of_another_machine() {
        let local_machine = 0x8000_0002_usize as Handle;
        let mut key = dangling();
        let machine = nul_wide(r"\\pc.invalid");
        let refused = ERROR_BAD_NETPATH as i32;
        assert_eq!(
            RegConnectRegistryW(machine.as_ptr(), local_machine, &mut key),
            refused
        );
        assert_eq!(
            RegConnectRegistryA(c"pc.invalid".as_ptr(), local_machine, &mut key),
            refused
        );
        assert_eq!(
            RegConnectRegistryExW(machine.as_ptr(), local_machine, 0, &mut key),
            refused
        );
        assert_eq!(
            RegConnectRegistryExA(c"pc.invalid".as_ptr(), local_machine, 0, &mut key),
            refused
        );
        // This machine's is the host's.
        assert_eq!(
            RegConnectRegistryW(std::ptr::null(), local_machine, &mut key),
            0
        );
        host!("advapi32.dll", "RegCloseKey": extern "system" fn(Handle) -> i32)(key);
    }

    #[test]
    fn com_stays_on_the_machine_and_off_http() {
        // A thread of its own, which starts COM for the one call that passes.
        std::thread::spawn(|| {
            let iid = iunknown();
            let iid = iid.as_ptr().cast();
            let null = std::ptr::null_mut();
            for (text, _) in HTTP_CLASSES {
                let class = guid_bytes(text).unwrap();
                let mut out = dangling();
                assert_eq!(CoCreateInstance(&class, null, 0x17, iid, &mut out), CLASS_NOT_REGISTERED);
                assert!(out.is_null());
                let mut out = dangling();
                let refused = CoGetClassObject(&class, 1, std::ptr::null(), iid, &mut out);
                assert_eq!(refused, CLASS_NOT_REGISTERED);
            }
            let machine = nul_wide("pc.invalid");
            let server = ServerInfo {
                reserved: 0,
                name: machine.as_ptr(),
                auth: std::ptr::null(),
                reserved2: 0,
            };
            let mut results = [MultiQi {
                iid,
                object: dangling(),
                hr: 0,
            }];
            let any = guid_bytes("{11111111-2222-3333-4444-555555555555}").unwrap();
            let given = CoCreateInstanceEx(&any, null, 0x14, &server, 1, results.as_mut_ptr());
            assert_eq!(given, SERVER_UNAVAILABLE);
            assert_eq!((results[0].object, results[0].hr), (null, SERVER_UNAVAILABLE));
            let mut out = dangling();
            assert_eq!(CoCreateInstance(&any, null, 0x10, iid, &mut out), SERVER_UNAVAILABLE);
            assert_eq!(CoGetClassObject(&any, 1, &server, iid, &mut out), SERVER_UNAVAILABLE);
            // Anything else is the host's, the remote context dropped: the
            // global interface table, in this process.
            let start = host!("ole32.dll", "CoInitializeEx": extern "system" fn(*const c_void, u32) -> Hresult);
            let stop = host!("ole32.dll", "CoUninitialize": extern "system" fn());
            assert!(start(std::ptr::null(), 0) >= 0);
            let table = guid_bytes("{00000323-0000-0000-C000-000000000046}").unwrap();
            let mut out = null;
            assert_eq!(CoCreateInstance(&table, null, 0x11, iid, &mut out), 0);
            assert!(!out.is_null());
            // SAFETY: an `IUnknown`; `Release` is its third method.
            unsafe {
                let vtable = *out.cast::<*const extern "system" fn(*mut c_void) -> u32>();
                (*vtable.add(2))(out);
            }
            stop();
        })
        .join()
        .unwrap();
        assert_eq!(
            guid_bytes("{2087c2f4-2cef-4953-a8ab-66779b670495}"),
            Some([
                0xf4, 0xc2, 0x87, 0x20, 0xef, 0x2c, 0x53, 0x49, 0xa8, 0xab, 0x66, 0x77, 0x9b, 0x67,
                0x04, 0x95
            ])
        );
    }

    #[test]
    fn winrt_networking_is_not_activated() {
        let create = host!("combase.dll", "WindowsCreateString": extern "system" fn(*const u16, u32, *mut *mut c_void) -> Hresult);
        let delete =
            host!("combase.dll", "WindowsDeleteString": extern "system" fn(*mut c_void) -> Hresult);
        let iid = iunknown();
        for class in [
            "Windows.Web.Http.HttpClient",
            "Windows.Networking.Sockets.StreamSocket",
            "Windows.Networking.BackgroundTransfer.BackgroundDownloader",
        ] {
            let text: Vec<u16> = class.encode_utf16().collect();
            let mut string = std::ptr::null_mut();
            assert_eq!(create(text.as_ptr(), text.len() as u32, &mut string), 0);
            let mut out = dangling();
            assert_eq!(
                RoActivateInstance(string, &mut out),
                NETWORK_UNREACHABLE,
                "{class}"
            );
            assert!(out.is_null());
            let mut out = dangling();
            let refused = RoGetActivationFactory(string, iid.as_ptr().cast(), &mut out);
            assert_eq!(refused, NETWORK_UNREACHABLE, "{class}");
            assert!(out.is_null());
            delete(string);
        }
    }

    /// XCurl, driven as a title drives it, at a listener on this machine:
    /// the transfer fails and nothing ever connects (WinHTTP's own is in
    /// `modules::net`).
    #[test]
    fn xcurl_transfers_never_open_a_socket() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let easy = xcurl::curl_easy_init();
        let url = CString::new(format!("http://127.0.0.1:{port}/minidump")).unwrap();
        const CURLOPT_URL: i32 = 10_002;
        const CURLE_COULDNT_RESOLVE_HOST: i32 = 6;
        assert_eq!(
            xcurl::curl_easy_setopt(easy, CURLOPT_URL, url.as_ptr() as usize),
            0
        );
        assert_eq!(xcurl::curl_easy_perform(easy), CURLE_COULDNT_RESOLVE_HOST);
        xcurl::curl_easy_cleanup(easy);
        std::thread::sleep(Duration::from_millis(200));
        let nothing = listener.accept().unwrap_err();
        assert_eq!(nothing.kind(), std::io::ErrorKind::WouldBlock);
    }
}

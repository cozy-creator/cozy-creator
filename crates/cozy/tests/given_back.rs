//! What a model gives back has left its process at once, with the binary's allocator (var-028): the engine looks a second later.
#![cfg(target_os = "linux")]
#[global_allocator]
static ALLOCATOR: platform::heap::Counted<mimalloc::MiMalloc> = platform::heap::Counted(mimalloc::MiMalloc);

#[test]
fn freed_memory_has_left_the_process() {
    let held = || platform::contain::host_memory::resident(std::process::id()).unwrap().anon >> 20;
    let before = held();
    let chats = std::thread::spawn(|| (0..256).map(|_| vec![1u8; 4 << 20]).collect::<Vec<_>>()).join().unwrap();
    let with = held();
    drop(chats);
    let dropped = held();
    platform::heap::give_back();
    let given = held();
    println!("{before} MiB, {with} with saved chats, {dropped} once they were dropped, {given} given back");
    assert!(with >= before + 1000 && given < before + 64);
}

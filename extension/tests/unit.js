// Unit tests for Yeet extension pure policy logic (run with: gjs -m extension/tests/unit.js)

import {InputPolicy, DoubleTap, RateLimiter, KIND} from '../lib/inputPolicy.js';

let passed = 0;
let failed = 0;

function test(name, fn) {
    try {
        fn();
        passed++;
    } catch (e) {
        failed++;
        printerr(`FAIL ${name}: ${e.message ?? e}`);
    }
}

function assertEq(a, b, msg = '') {
    if (a !== b)
        throw new Error(`${msg} expected ${JSON.stringify(b)}, got ${JSON.stringify(a)}`);
}

test('physical hardware device is never treated as injected and always may approve', () => {
    const p = new InputPolicy();
    const mouse = {key: 'hw1', node: '/dev/input/event4', name: 'Logitech Mouse'};
    p.deviceAdded(mouse, 100);
    p.claimWindow(0, 500);
    assertEq(p.isInjected(mouse), false);
    assertEq(p.mayApprove(mouse), true);
});

test('claimed virtual EIS device is injected and CANNOT approve', () => {
    const p = new InputPolicy();
    const eisPtr = {key: 'v1', node: null, name: 'libei pointer'};
    const otherVirt = {key: 'v2', node: null, name: 'Remote RDP'};
    p.deviceAdded(otherVirt, 50);
    p.deviceAdded(eisPtr, 200);
    const claimed = p.claimWindow(150, 350);
    assertEq(claimed.length, 1);
    assertEq(claimed[0], 'libei pointer');
    assertEq(p.isInjected(eisPtr), true);
    assertEq(p.mayApprove(eisPtr), false, 'own EIS device must never spoof approval');
    assertEq(p.isInjected(otherVirt), false);
    assertEq(p.mayApprove(otherVirt), true);
});

test('double escape detects fast double tap and ignores slow taps', () => {
    const dt = new DoubleTap(400);
    assertEq(dt.tap(1000), false);
    assertEq(dt.tap(1250), true);
    assertEq(dt.tap(1300), false);
    assertEq(dt.tap(2000), false);
});

test('rate limiter lets takeover input override away', () => {
    const emitted = [];
    let cb = null;
    const rl = new RateLimiter(50, k => emitted.push(k), (_ms, fn) => { cb = fn; return 1; }, () => {});
    rl.push(KIND.AWAY, 100);
    rl.push(KIND.POINTER, 110);
    rl.push(KIND.AWAY, 120); // must not overwrite pending POINTER
    cb();
    assertEq(emitted.length, 2);
    assertEq(emitted[0], KIND.AWAY);
    assertEq(emitted[1], KIND.POINTER);
});

test('synthetic null-device and IM/OTHER events never trigger phantom user takeover', () => {
    const p = new InputPolicy();
    const mouse = {key: 'hw1', node: '/dev/input/event4', name: 'Logitech Mouse'};
    const eisKbd = {key: 'v1', node: null, name: 'Virtual keyboard device for seat'};
    p.deviceAdded(eisKbd, 200);
    p.claimWindow(150, 350);

    // Null source_device (GTK4/IBus IM_PREEDIT/IM_COMMIT) must NOT halt Hands, and MUST NOT approve
    assertEq(p.isUserTakeover(null, KIND.KEY), false);
    assertEq(p.isUserTakeover(null, KIND.OTHER), false);
    assertEq(p.mayApprove(null), false);

    // KIND.OTHER (ENTER/LEAVE/IM events) never halts Hands even from a device
    assertEq(p.isUserTakeover(mouse, KIND.OTHER), false);
    // Real physical mouse/keyboard input ALWAYS triggers takeover
    assertEq(p.isUserTakeover(mouse, KIND.POINTER), true);
    assertEq(p.isUserTakeover(mouse, KIND.KEY), true);
    // Own claimed EIS device (or re-exposed seat device with same name) never triggers takeover
    assertEq(p.isUserTakeover(eisKbd, KIND.KEY), false);
    assertEq(p.isUserTakeover({key: 'v1-recreated', node: null, name: 'Virtual keyboard device for seat'}, KIND.KEY), false);
});

print(`extension unit tests: ${passed} passed, ${failed} failed`);
if (failed > 0)
    imports.system.exit(1);

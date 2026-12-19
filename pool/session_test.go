package pool

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func newSessionTestPool(t *testing.T, keys []string) *Pool {
	t.Helper()
	dir := t.TempDir()
	keysFile := filepath.Join(dir, "keys.txt")
	proxiesFile := filepath.Join(dir, "proxies.txt")
	if err := os.WriteFile(keysFile, []byte(strings.Join(keys, "\n")+"\n"), 0600); err != nil {
		t.Fatalf("write keys: %v", err)
	}
	if err := os.WriteFile(proxiesFile, []byte(""), 0600); err != nil {
		t.Fatalf("write proxies: %v", err)
	}
	p, err := NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	return p
}

func TestSessionLeasePinningAndIsolation(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-A-000000001", "key-B-000000002", "key-C-000000003"})

	hintA := SessionHint{
		Turn1Hash:  "hash-a-1",
		MsgCount:   1,
		Label:      "Agent A task",
		PinAllowed: true,
	}
	hintB := SessionHint{
		Turn1Hash:  "hash-b-1",
		MsgCount:   1,
		Label:      "Agent B task",
		PinAllowed: true,
	}

	slotA, relA, err := p.AcquireSlotForSession(context.Background(), hintA, nil)
	if err != nil {
		t.Fatalf("acquire A: %v", err)
	}
	relA()

	// Between turns, slotA must remain leased.
	st := p.Stats()
	if st.LeasedKeys != 1 {
		t.Fatalf("expected 1 leased key, got %d", st.LeasedKeys)
	}
	if st.Slots[slotA.Index].Status != "leased" {
		t.Fatalf("expected slot #%d status=leased, got %s", slotA.Index, st.Slots[slotA.Index].Status)
	}
	if st.Slots[slotA.Index].SessionID == "" {
		t.Fatalf("expected non-empty session_id on leased slot")
	}

	// Agent B arriving while A is paused must get a DIFFERENT slot.
	slotB, relB, err := p.AcquireSlotForSession(context.Background(), hintB, nil)
	if err != nil {
		t.Fatalf("acquire B: %v", err)
	}
	relB()
	if slotB.Index == slotA.Index {
		t.Fatalf("expected agent B to get different slot from A (%d)", slotA.Index)
	}

	// Follow-up from A arriving immediately (faster than 1.25s micro-cooldown)
	// must wait and STAY on slotA instead of jumping to slotC.
	hintA2 := SessionHint{
		Turn1Hash:  "hash-a-1",
		Turn2Hash:  "hash-a-2",
		MsgCount:   3,
		Label:      "Agent A task",
		PinAllowed: true,
	}
	start := time.Now()
	slotA2, relA2, err := p.AcquireSlotForSession(context.Background(), hintA2, nil)
	if err != nil {
		t.Fatalf("acquire A turn 2: %v", err)
	}
	relA2()
	if slotA2.Index != slotA.Index {
		t.Fatalf("expected agent A turn 2 to stay on slot #%d, got #%d", slotA.Index, slotA2.Index)
	}
	if time.Since(start) < 900*time.Millisecond {
		t.Errorf("expected A turn 2 to wait for micro-cooldown on its own slot, elapsed=%v", time.Since(start))
	}
}

func TestSessionCollisionSameFirstMessage(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-1-000000001", "key-2-000000002", "key-3-000000003"})

	// Chat 1 starts with "привет" and gets a model reply ("reply-1").
	s1, rel1, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		Turn1Hash: "hello-hash", MsgCount: 1, Label: "привет", PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("chat1 turn1: %v", err)
	}
	rel1()

	// Advance chat 1 with Turn2Hash = reply-1.
	p.mu.Lock()
	p.slots[s1.Index].MicroCooldownUntil = time.Time{}
	p.slots[s1.Index].CooldownUntil = time.Time{}
	p.mu.Unlock()

	s1b, rel1b, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		Turn1Hash: "hello-hash", Turn2Hash: "reply-1", MsgCount: 3, Label: "привет", PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("chat1 turn2: %v", err)
	}
	rel1b()
	if s1b.Index != s1.Index {
		t.Fatalf("expected chat1 turn2 to stay on slot #%d, got #%d", s1.Index, s1b.Index)
	}

	// Chat 2 starts with the SAME "привет" (Turn2Hash == "", MsgCount == 1).
	// Since chat 1 already progressed past turn 1, chat 2 MUST get a different slot.
	s2, rel2, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		Turn1Hash: "hello-hash", MsgCount: 1, Label: "привет", PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("chat2 turn1: %v", err)
	}
	rel2()
	if s2.Index == s1.Index {
		t.Fatalf("expected chat2 (same first message) to get new slot, got same #%d", s1.Index)
	}

	// Chat 3 has the same Turn1Hash but DIFFERENT Turn2Hash ("reply-2").
	s3, rel3, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		Turn1Hash: "hello-hash", Turn2Hash: "reply-2", MsgCount: 3, Label: "привет", PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("chat3: %v", err)
	}
	rel3()
	if s3.Index != s2.Index {
		// Wait: s2 had Turn2Hash == "" and was pending, so chat3 may attach to s2 (pending turn1!).
		// Let's verify chat3 did NOT steal chat1's slot.
		if s3.Index == s1.Index {
			t.Fatalf("expected chat3 NOT to steal chat1 slot #%d", s1.Index)
		}
	}
}

func TestSessionRebindOnErrors(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003", "key-3-000000004"})

	hint := SessionHint{ExplicitID: "sess-err", Label: "err test", PinAllowed: true}

	// 1. Handle429
	s0, rel0, err := p.AcquireSlotForSession(context.Background(), hint, nil)
	if err != nil {
		t.Fatalf("acquire s0: %v", err)
	}
	rel0()
	p.Handle429(s0, []byte("RPM limit"))

	s1, rel1, err := p.AcquireSlotForSession(context.Background(), hint, map[int]bool{s0.Index: true})
	if err != nil {
		t.Fatalf("rebind after 429: %v", err)
	}
	rel1()
	if s1.Index == s0.Index {
		t.Fatalf("expected rebind away from 429 slot #%d", s0.Index)
	}

	// 2. MarkDead
	p.MarkDead(s1, "invalid key")
	s2, rel2, err := p.AcquireSlotForSession(context.Background(), hint, map[int]bool{s0.Index: true, s1.Index: true})
	if err != nil {
		t.Fatalf("rebind after dead: %v", err)
	}
	rel2()
	if s2.Index == s0.Index || s2.Index == s1.Index {
		t.Fatalf("expected rebind away from dead slot #%d", s1.Index)
	}

	// 3. MarkNetworkError
	p.MarkNetworkError(s2, errors.New("dial tcp timeout"))
	s3, rel3, err := p.AcquireSlotForSession(context.Background(), hint, map[int]bool{s0.Index: true, s1.Index: true, s2.Index: true})
	if err != nil {
		t.Fatalf("rebind after net err: %v", err)
	}
	rel3()
	if s3.Index == s0.Index || s3.Index == s1.Index || s3.Index == s2.Index {
		t.Fatalf("expected rebind to fresh slot, got #%d", s3.Index)
	}
}

func TestSessionTTLExpiryAndLRUEviction(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002"})
	p.SetSessionLeaseTTL(150 * time.Millisecond)

	sA, relA, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		ExplicitID: "A", Label: "A", PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("acquire A: %v", err)
	}
	relA()

	time.Sleep(220 * time.Millisecond)
	st := p.Stats()
	if st.LeasedKeys != 0 {
		t.Fatalf("expected lease A to expire, leased_keys=%d", st.LeasedKeys)
	}
	if st.Slots[sA.Index].Status != "alive" && st.Slots[sA.Index].Status != "cooldown" {
		t.Fatalf("expected expired slot to return to alive/cooldown, got %s", st.Slots[sA.Index].Status)
	}

	// LRU eviction test with 2 keys.
	p.SetSessionLeaseTTL(10 * time.Minute)
	p.MarkAlive(p.slots[0])
	p.MarkAlive(p.slots[1])

	slotA, rA, _ := p.AcquireSlotForSession(context.Background(), SessionHint{ExplicitID: "old-A", PinAllowed: true}, nil)
	rA()
	p.mu.Lock()
	p.slots[slotA.Index].MicroCooldownUntil = time.Time{}
	p.slots[slotA.Index].CooldownUntil = time.Time{}
	p.sessions[p.slots[slotA.Index].LeaseSessionID].LastUsed = time.Now().Add(-5 * time.Minute)
	p.mu.Unlock()

	slotB, rB, _ := p.AcquireSlotForSession(context.Background(), SessionHint{ExplicitID: "new-B", PinAllowed: true}, nil)
	rB()
	p.mu.Lock()
	p.slots[slotB.Index].MicroCooldownUntil = time.Time{}
	p.slots[slotB.Index].CooldownUntil = time.Time{}
	p.sessions[p.slots[slotB.Index].LeaseSessionID].LastUsed = time.Now().Add(-10 * time.Second)
	p.mu.Unlock()

	slotC, rC, err := p.AcquireSlotForSession(context.Background(), SessionHint{ExplicitID: "new-C", PinAllowed: true}, nil)
	if err != nil {
		t.Fatalf("acquire C (LRU eviction): %v", err)
	}
	rC()
	if slotC.Index != slotA.Index {
		t.Fatalf("expected C to evict oldest idle session A (slot #%d), got slot #%d", slotA.Index, slotC.Index)
	}
}

func TestManualReleaseLeases(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002"})

	s0, r0, _ := p.AcquireSlotForSession(context.Background(), SessionHint{ExplicitID: "s0", PinAllowed: true}, nil)
	r0()
	s1, r1, _ := p.AcquireSlotForSession(context.Background(), SessionHint{ExplicitID: "s1", PinAllowed: true}, nil)
	// Keep s1 InUse!

	if !p.ReleaseLeaseBySlot(s0.Index) {
		t.Fatalf("expected ReleaseLeaseBySlot(%d) to return true", s0.Index)
	}
	if p.ReleaseLeaseBySlot(s0.Index) {
		t.Fatalf("expected second ReleaseLeaseBySlot(%d) to return false", s0.Index)
	}

	// ReleaseAllIdleLeases must NOT touch active InUse slot s1.
	released := p.ReleaseAllIdleLeases()
	if released != 0 {
		t.Fatalf("expected 0 idle leases released while s1 is InUse, got %d", released)
	}
	r1()
	released = p.ReleaseAllIdleLeases()
	if released != 1 {
		t.Fatalf("expected 1 idle lease released after s1 finished, got %d", released)
	}
	_ = s1
}

func TestSessionConcurrentRace(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003", "key-3-000000004"})
	p.SetSessionLeaseTTL(10 * time.Minute)

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			hint := SessionHint{
				ExplicitID: "agent-" + string(rune('a'+id)),
				Label:      "race test",
				PinAllowed: true,
			}
			for j := 0; j < 2; j++ {
				ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
				s, rel, err := p.AcquireSlotForSession(ctx, hint, nil)
				cancel()
				if err != nil {
					t.Errorf("agent %d iter %d err: %v", id, j, err)
					return
				}
				_ = p.Stats()
				rel()
				_ = s
			}
		}(i)
	}
	wg.Wait()
}

func TestSessionEmptyTurn2HashContinuationAndFreshTurn1(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003"})

	// Conversation progresses 1 -> 3 -> 5 -> 7 with empty Turn2Hash.
	clearCooldown := func(idx int) {
		p.mu.Lock()
		p.slots[idx].MicroCooldownUntil = time.Time{}
		p.slots[idx].CooldownUntil = time.Time{}
		p.mu.Unlock()
	}

	var firstIdx int
	for i, mc := range []int{1, 3, 5, 7} {
		s, rel, err := p.AcquireSlotForSession(context.Background(), SessionHint{
			Turn1Hash:  "empty-t2-hash",
			Turn2Hash:  "",
			MsgCount:   mc,
			Label:      "continuation",
			PinAllowed: true,
		}, nil)
		if err != nil {
			t.Fatalf("acquire MsgCount=%d: %v", mc, err)
		}
		rel()
		clearCooldown(s.Index)
		if i == 0 {
			firstIdx = s.Index
		} else if s.Index != firstIdx {
			t.Fatalf("expected MsgCount=%d to stay on slot #%d, got #%d", mc, firstIdx, s.Index)
		}
	}

	// Expire the retry window on the existing lease (LastMsgCount=7 > 1).
	p.mu.Lock()
	sid := p.slots[firstIdx].LeaseSessionID
	p.sessions[sid].LastUsed = time.Now().Add(-sameTurnRetryWindow - time.Second)
	p.mu.Unlock()

	// A new conversation with MsgCount == 1 must NOT stick to the old lease with LastMsgCount > 1.
	freshSlot, relFresh, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		Turn1Hash:  "empty-t2-hash",
		Turn2Hash:  "",
		MsgCount:   1,
		Label:      "new chat",
		PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("acquire fresh MsgCount=1: %v", err)
	}
	relFresh()
	if freshSlot.Index == firstIdx {
		t.Fatalf("expected fresh MsgCount=1 after window to get a different slot from #%d", firstIdx)
	}
}

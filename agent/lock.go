// lock.go — single-instance enforcement + shm reconciliation at startup.
//
// Principle: "reconciliation at startup", not "cleanup at exit".
// Under SIGKILL, OOM, or node pressure no exit hook ever runs — in practice 6 orphaned
// loaders and 6 collectors piled up in a single day, and the previous script's unconditional
// `rm -rf /dev/shm/bpftime*` could stomp on a live loader's shm.
//
// The ordering is what creates consistency:
//  1. Acquire the flock — failure means another instance is alive, so exit immediately with
//     a clear error (loud failure instead of silent corruption).
//  2. If acquired, every bpftime shm that exists right now is an orphan (a live owner would
//     have been caught in 1) — remove them safely.
//  3. The flock is tied to the fd lifetime, so the kernel releases it automatically even on
//     death by SIGKILL.
package main

import (
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// acquireLock attempts an exclusive flock. On failure it returns an error carrying the
// holder's pid. The returned file stays open for the process lifetime — the lock is released
// the moment it is closed.
func acquireLock(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("failed to open lock file %s: %w", path, err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		buf := make([]byte, 32)
		n, _ := f.Read(buf)
		f.Close()
		return nil, fmt.Errorf(
			"another gsonar agent is running (lock %s, holder pid %s) — "+
				"refusing duplicate startup: it causes silent data corruption via shm collision",
			path, strings.TrimSpace(string(buf[:n])))
	}
	// record the holder (diagnostics — flock itself does the locking)
	f.Truncate(0)
	f.Seek(0, 0)
	fmt.Fprintf(f, "%d\n", os.Getpid())
	f.Sync()
	return f, nil
}

// reconcileShm is called while holding the lock. Every bpftime shm existing at this point is
// an orphan, so remove it. The collector (syscall-server) opens shm in its LD_PRELOAD
// constructor, so this must be called **before** the collector exec.
func reconcileShm() {
	m, _ := filepath.Glob("/dev/shm/bpftime*")
	for _, p := range m {
		if err := os.Remove(p); err == nil {
			log.Printf("[lock] removed orphaned shm: %s (residue of a previous instance's abnormal exit)", p)
		}
	}
}

// cleanupShm collects our own shm on the normal exit path (harmless if absent).
func cleanupShm() {
	m, _ := filepath.Glob("/dev/shm/bpftime*")
	for _, p := range m {
		os.Remove(p)
	}
}

// tail.go — follows the agent's CSV output file.
//
// The agent appends rows to -out (/var/lib/gsonar/all.csv) and never rewrites
// them, so following is a plain "read to EOF, wait, read again" loop. Three
// discontinuities have to be handled anyway:
//
//   - a partially written final line. csv.Reader would happily parse the half
//     of a row that has landed, so lines are assembled here first and only a
//     line terminated by '\n' is parsed. The remainder is carried over.
//   - truncation/rotation: the file shrinks (an operator clears it, or the
//     agent restarts with a fresh file). Detected by size going backwards; the
//     reader reopens at 0.
//   - startup backfill: the dashboard is usually started long after the agent,
//     so it seeks back a bounded number of bytes and replays from the next row
//     boundary. Bounded rather than whole-file because all.csv grows by a few
//     MB per minute once per-event rows (kind=sevt) are on.
//
// Rows are handed to the sink as raw fields; the store decides what to keep.
package main

import (
	"bufio"
	"io"
	"log"
	"os"
	"strings"
	"time"
)

type tailer struct {
	path     string
	backfill int64 // bytes to replay on open (0 = start at EOF)
	poll     time.Duration
	sink     func([]string)
	onReopen func()
}

func newTailer(path string, backfill int64, sink func([]string), onReopen func()) *tailer {
	return &tailer{path: path, backfill: backfill, poll: 200 * time.Millisecond,
		sink: sink, onReopen: onReopen}
}

// run never returns; a missing file is a normal state (the agent may not have
// written yet), so it retries instead of failing.
func (t *tailer) run() {
	for {
		f, err := os.Open(t.path)
		if err != nil {
			log.Printf("csv: %v — retrying in 2s", err)
			time.Sleep(2 * time.Second)
			continue
		}
		t.follow(f)
		f.Close()
		if t.onReopen != nil {
			t.onReopen()
		}
		time.Sleep(time.Second)
	}
}

func (t *tailer) follow(f *os.File) {
	st, err := f.Stat()
	if err != nil {
		return
	}
	size := st.Size()
	off := size - t.backfill
	if off < 0 {
		off = 0
	}
	if _, err := f.Seek(off, io.SeekStart); err != nil {
		return
	}
	br := bufio.NewReaderSize(f, 1<<20)
	if off > 0 { // land on a row boundary — the seek almost certainly split one
		if _, err := br.ReadString('\n'); err != nil {
			return
		}
	}
	log.Printf("csv: following %s from offset %d (size %d)", t.path, off, size)

	var partial strings.Builder
	prev := size
	for {
		chunk, err := br.ReadString('\n')
		if err == nil {
			if partial.Len() > 0 {
				partial.WriteString(chunk)
				chunk = partial.String()
				partial.Reset()
			}
			t.sink(splitRow(chunk))
			continue
		}
		partial.WriteString(chunk) // incomplete tail — hold it for the next read
		if err != io.EOF {
			log.Printf("csv: read error: %v — reopening", err)
			return
		}
		time.Sleep(t.poll)
		st, err := os.Stat(t.path)
		if err != nil {
			return // file gone — reopen from the outer loop
		}
		if st.Size() < prev {
			log.Printf("csv: truncation detected (%d < %d) — reopening", st.Size(), prev)
			return
		}
		prev = st.Size()
	}
}

// splitRow is a comma splitter rather than encoding/csv: every column the agent
// writes is a number, a UID, a symbol name or a bare word, so quoting never
// occurs, and this avoids re-creating a csv.Reader on every partial line.
func splitRow(line string) []string {
	line = strings.TrimRight(line, "\r\n")
	if line == "" {
		return nil
	}
	return strings.Split(line, ",")
}

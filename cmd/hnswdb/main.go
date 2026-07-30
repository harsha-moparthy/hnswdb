// Command hnswdb runs the vector database HTTP server.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/harsha-moparthy/hnswdb/api"
	"github.com/harsha-moparthy/hnswdb/db"
)

func main() {
	addr := flag.String("addr", ":6333", "listen address")
	load := flag.String("load", "", "directory of .snap collection snapshots to load on start")
	verbose := flag.Bool("v", false, "debug logging")
	flag.Parse()

	level := slog.LevelInfo
	if *verbose {
		level = slog.LevelDebug
	}
	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))

	srv := api.NewServer(log)
	if *load != "" {
		entries, err := os.ReadDir(*load)
		if err != nil {
			log.Error("read snapshot dir", "err", err)
			os.Exit(1)
		}
		for _, e := range entries {
			if e.IsDir() || !strings.HasSuffix(e.Name(), ".snap") {
				continue
			}
			path := filepath.Join(*load, e.Name())
			c, err := db.LoadCollection(path)
			if err != nil {
				log.Error("load snapshot", "path", path, "err", err)
				os.Exit(1)
			}
			if err := srv.AddCollection(c); err != nil {
				log.Error("register collection", "err", err)
				os.Exit(1)
			}
			log.Info("loaded collection", "name", c.Config().Name, "points", c.Stats().Points)
		}
	}

	log.Info("hnswdb listening", "addr", *addr)
	if err := http.ListenAndServe(*addr, srv); err != nil {
		log.Error("server", "err", err)
		os.Exit(1)
	}
}

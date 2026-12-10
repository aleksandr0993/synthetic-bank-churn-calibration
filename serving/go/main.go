package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"
)

func main() {
	address := flag.String("addr", "127.0.0.1:8080", "HTTP address")
	modelPath := flag.String("model", "../generated/model.json", "JSON model artifact")
	workers := flag.Int("workers", min(runtime.GOMAXPROCS(0), 128), "global inference concurrency")
	inflight := flag.Int("max-inflight", 64, "maximum concurrent prediction requests")
	deadline := flag.Duration("timeout", 2*time.Second, "inference deadline")
	flag.Parse()
	if *workers < 1 || *workers > 128 || *inflight < 1 || *inflight > 1024 || *deadline <= 0 || *deadline > 5*time.Second {
		log.Fatal("invalid serving limits")
	}
	model, err := loadModel(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	svc := newService(model, *workers, *inflight, *deadline)
	server := &http.Server{Addr: *address, Handler: svc.routes(), ReadHeaderTimeout: 2 * time.Second,
		ReadTimeout: 3 * time.Second, WriteTimeout: 10 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 32 << 10}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		deadline, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = server.Shutdown(deadline)
	}()
	fmt.Printf("Serving %s at %s\n", model.ID, *address)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}

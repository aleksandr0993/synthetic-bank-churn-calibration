package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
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
	listener, err := net.Listen("tcp", *address)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Serving %s at %s\n", model.ID, listener.Addr())
	if err := serveUntilStopped(ctx, server, listener, 10*time.Second); err != nil {
		log.Fatal(err)
	}
}

// Serve returns as soon as Shutdown closes the listener, before active
// requests finish. Keep the process alive until the drain completes.
func serveUntilStopped(ctx context.Context, server *http.Server, listener net.Listener, timeout time.Duration) error {
	done := make(chan error, 1)
	go func() { done <- server.Serve(listener) }()
	select {
	case err := <-done:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
		deadline, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		shutdownErr := server.Shutdown(deadline)
		if shutdownErr != nil {
			// End remaining connections once the configured drain expires.
			_ = server.Close()
		}
		serveErr := <-done
		if shutdownErr != nil {
			return fmt.Errorf("graceful shutdown: %w", shutdownErr)
		}
		if !errors.Is(serveErr, http.ErrServerClosed) {
			return serveErr
		}
		return nil
	}
}

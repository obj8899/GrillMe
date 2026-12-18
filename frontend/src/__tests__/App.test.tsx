import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "../App";
import * as healthApi from "@/api/health";

describe("App root component", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
      },
    });
    vi.spyOn(healthApi, "checkBackendHealth").mockResolvedValue({
      status: "healthy",
      service: "grillme-backend",
      version: "0.1.0",
      environment: "development",
    });
  });

  it("renders Navbar and WelcomeOverviewPage hero without crashing", async () => {
    render(
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    );

    expect(screen.getByRole("link", { name: /grillme technical interviewer/i })).toBeInTheDocument();
    expect(screen.getByText(/grill me on/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /start practice session/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/backend v0.1.0/i)).toBeInTheDocument();
    });
  });
});


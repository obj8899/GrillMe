# GrillMe Frontend — React + Vite + TypeScript

Production-oriented, developer-focused React frontend application for **GrillMe**, an AI-powered mock technical interviewer for your public GitHub projects.

---

## 1. Tech Stack

- **Framework:** React 18.3.1 + Vite 6
- **Language:** TypeScript 5
- **Styling:** Tailwind CSS 3 (dark-first aesthetic, CSS variables)
- **Routing:** React Router DOM 6
- **Server State & Caching:** TanStack Query 5
- **Client Session Store:** Zustand 5 (with `localStorage` persistence)
- **HTTP Client:** Axios with normalized `ApiError` interceptors
- **Icons:** Lucide React
- **Code & Markdown:** PrismJS + React-Markdown
- **Testing:** Vitest + React Testing Library + jsdom

---

## 2. Getting Started

### Prerequisites

- **Node.js:** v18.0.0 or higher (v22+ recommended)
- **npm:** v9.0.0 or higher
- **GrillMe Backend:** Running locally at `http://127.0.0.1:8000`

### Installation

```bash
# From the repository root
cd frontend

# Install dependencies
npm install
```

### Environment Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Default configuration:
```ini
VITE_API_BASE_URL=http://127.0.0.1:8000
```

> **Note on Port 5173:** The backend CORS middleware (`backend/app/core/config.py`) explicitly permits `http://localhost:5173` and `http://127.0.0.1:5173`. `vite.config.ts` enforces `strictPort: true` to prevent CORS issues.

---

## 3. Available Scripts

| Script | Command | Purpose |
|---|---|---|
| **`npm run dev`** | `vite` | Starts local development server on `http://127.0.0.1:5173` |
| **`npm run build`** | `tsc && vite build` | Type-checks and builds optimized static assets into `dist/` |
| **`npm run preview`** | `vite preview` | Serves production build locally |
| **`npm run test`** | `vitest run` | Runs all unit and component tests once |
| **`npm run test:watch`** | `vitest` | Runs tests in interactive watch mode |
| **`npm run typecheck`** | `tsc --noEmit` | Validates TypeScript types across the codebase |

---

## 4. Project Directory Layout

```
frontend/src/
├── api/             # Centralized Axios client & typed API endpoints
│   ├── client.ts    # Base Axios instance with ApiError normalization
│   ├── health.ts    # Backend health check endpoint (/api/health)
│   ├── ingestion.ts # Ingestion and RAG indexing endpoints
│   ├── interview.ts # LangGraph interview lifecycle endpoints
│   └── report.ts    # Phase 5 report retrieval (JSON & Markdown)
├── components/      # UI component library
│   ├── common/      # Atomic foundational components (Button, Badge, Card, etc.)
│   └── layout/      # AppLayout shell, Navbar with live backend status
├── pages/           # Application views
│   ├── WelcomeOverviewPage.tsx # Polished overview hero & architecture showcase
│   └── PlaceholderPage.tsx     # Phased route placeholders (Phases 6C & 6D)
├── store/           # Zustand state management
│   └── sessionStore.ts # Active interview ID & cached session history
├── types/           # TypeScript contracts mirroring backend Pydantic models
│   ├── api.ts
│   ├── ingestion.ts
│   ├── interview.ts
│   ├── rag.ts
│   └── report.ts    # ComprehensiveReport, PerformanceBand, DimensionSummary, etc.
└── test/            # Vitest setup & mocks
```

---

## 5. Backend Connection Requirements

To interact with the backend API:
1. Ensure the Python virtual environment is active in the repository root:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Start the FastAPI development server:
   ```powershell
   uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
   ```
3. The Navbar in the frontend will automatically detect the backend and display a green `Backend v0.1.0` badge.


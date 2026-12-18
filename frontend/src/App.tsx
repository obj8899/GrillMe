import React from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { AppLayout } from "@/components/layout/AppLayout";
import { WelcomeOverviewPage } from "@/pages/WelcomeOverviewPage";
import { RepositorySetupPage } from "@/pages/RepositorySetupPage";
import { InterviewConfigurationPage } from "@/pages/InterviewConfigurationPage";
import { ActiveInterviewPage } from "@/pages/ActiveInterviewPage";
import { PerformanceReportPage } from "@/pages/PerformanceReportPage";
import { InterviewHistoryPage } from "@/pages/InterviewHistoryPage";

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <AppLayout>
        <Routes>
          <Route path="/" element={<WelcomeOverviewPage />} />
          <Route path="/setup" element={<RepositorySetupPage />} />
          <Route path="/configure" element={<InterviewConfigurationPage />} />
          <Route path="/history" element={<InterviewHistoryPage />} />
          <Route path="/interview/:interviewId" element={<ActiveInterviewPage />} />
          <Route path="/report/:interviewId" element={<PerformanceReportPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppLayout>
    </BrowserRouter>
  );
};

export default App;


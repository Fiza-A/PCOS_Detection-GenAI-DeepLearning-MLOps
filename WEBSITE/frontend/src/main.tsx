import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import Layout from "./components/Layout";
import { LinkButton } from "./components/ui";
import { StoreProvider } from "./lib/store";
import About from "./pages/About";
import Assess from "./pages/Assess";
import Assistant from "./pages/Assistant";
import Doctors from "./pages/Doctors";
import Home from "./pages/Home";
import Profile from "./pages/Profile";
import Research from "./pages/Research";
import Result from "./pages/Result";

function NotFound() {
  return (
    <div className="mx-auto max-w-xl px-4 py-24 text-center">
      <div className="text-6xl font-extrabold text-gradient">404</div>
      <p className="mt-3 text-ink-2">This page doesn't exist.</p>
      <LinkButton to="/" className="mt-6">Go home</LinkButton>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <StoreProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Home />} />
            <Route path="assess" element={<Assess />} />
            <Route path="result" element={<Result />} />
            <Route path="assistant" element={<Assistant />} />
            <Route path="doctors" element={<Doctors />} />
            <Route path="profile" element={<Profile />} />
            <Route path="research" element={<Research />} />
            <Route path="about" element={<About />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </StoreProvider>
  </StrictMode>,
);

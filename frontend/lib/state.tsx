"use client";

// Session state: identifiers only. Images, coefficients and reconstructions stay
// on the server; components fetch what they display.

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { get, type ImageMeta, type MethodSpec } from "./api";

type Lab = {
  image: ImageMeta | null;
  setImage: (m: ImageMeta | null) => void;
  modelId: string | null;
  setModelId: (id: string | null) => void;
  methods: MethodSpec[];
  backend: "unknown" | "up" | "down";
  refreshKey: number;
  bump: () => void;
};

const Ctx = createContext<Lab | null>(null);

export function LabProvider({ children }: { children: React.ReactNode }) {
  const [image, setImageState] = useState<ImageMeta | null>(null);
  const [modelId, setModelIdState] = useState<string | null>(null);
  const [methods, setMethods] = useState<MethodSpec[]>([]);
  const [backend, setBackend] = useState<Lab["backend"]>("unknown");
  const [refreshKey, setRefresh] = useState(0);

  useEffect(() => {
    get<{ methods: MethodSpec[] }>("/methods")
      .then((r) => {
        setMethods(r.methods);
        setBackend("up");
      })
      .catch(() => setBackend("down"));
    const iid = localStorage.getItem("e2i.image");
    const mid = localStorage.getItem("e2i.model");
    if (iid) get<ImageMeta>(`/images/${iid}`).then(setImageState).catch(() => localStorage.removeItem("e2i.image"));
    if (mid) setModelIdState(mid);
  }, []);

  const setImage = useCallback((m: ImageMeta | null) => {
    setImageState(m);
    if (m) localStorage.setItem("e2i.image", m.id);
    else localStorage.removeItem("e2i.image");
  }, []);
  const setModelId = useCallback((id: string | null) => {
    setModelIdState(id);
    if (id) localStorage.setItem("e2i.model", id);
    else localStorage.removeItem("e2i.model");
  }, []);
  const bump = useCallback(() => setRefresh((k) => k + 1), []);

  return <Ctx.Provider value={{ image, setImage, modelId, setModelId, methods, backend, refreshKey, bump }}>{children}</Ctx.Provider>;
}

export function useLab() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useLab outside LabProvider");
  return c;
}

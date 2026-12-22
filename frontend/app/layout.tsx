import type { Metadata } from "next";
import Shell from "@/components/Shell";
import "./globals.css";

export const metadata: Metadata = {
  title: "Equation2Image — mathematical image representation laboratory",
  description: "Fourier, wavelet, DCT, low-rank, functional, geometric and sparse representations of images, with independent reconstruction and rate-distortion analysis.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}

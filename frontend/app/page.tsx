import { redirect } from "next/navigation";

// The app opens on Image → Equation (there is no overview page).
export default function Home() {
  redirect("/image-to-equation");
}

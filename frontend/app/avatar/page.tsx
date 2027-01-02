import type { Metadata } from "next";
import AvatarStudio from "./AvatarStudio";

export const metadata: Metadata = {
  title: "Live avatar · FaceShield AI",
  description: "Local webcam-driven VRM avatar preview and virtual camera output.",
};

export default function AvatarPage() {
  return <AvatarStudio />;
}

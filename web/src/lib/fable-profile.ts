export type FableProfile = "apple-fast" | "portable-safe"

export interface FableAdapterIdentity {
  vendor?: string
  architecture?: string
  device?: string
  description?: string
}

export function selectFableProfile(info: FableAdapterIdentity | null | undefined): FableProfile {
  const identity = [info?.vendor, info?.architecture, info?.device, info?.description]
    .filter(Boolean)
    .join(" ")
    .toLowerCase()
  return identity.includes("apple") ? "apple-fast" : "portable-safe"
}

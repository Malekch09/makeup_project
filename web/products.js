// Catalogue of makeup products sold in Tunisia.
//
// IMPORTANT: colours (hex) are APPROXIMATE, estimated from shade names and
// shop descriptions. Before a real launch, take each colour from a photo of
// the product swatch. Shades marked `indicative: true` use a descriptive name
// instead of the brand's official shade name.
//
// To add a product: copy a block, change the fields, done.
// category: "lipstick" | "blush" | "foundation" | "concealer"
// finish:   "mat" | "satin" | "gloss"

export const CATEGORIES = [
  { id: "foundation", label: "Fond de teint" },
  { id: "concealer",  label: "Anti-cernes" },
  { id: "blush",      label: "Blush" },
  { id: "lipstick",   label: "Rouge à lèvres" },
];

export const CATALOG = [
  // ------------------------------------------------------------------ LIPSTICK
  {
    id: "doris-matte-velvet", brand: "Doris", tunisian: true,
    name: "Gloss Matte Velvet", category: "lipstick", finish: "mat",
    shades: [
      { name: "n°01", desc: "beige rosé", hex: "#C98B85" },
      { name: "n°02 Secret", desc: "nude rosé", hex: "#B97A78" },
      { name: "n°04 Bestie", desc: "rose profond", hex: "#B0405F" },
      { name: "n°13", desc: "rose intense", hex: "#D2386C" },
      { name: "n°14", desc: "rouge vif", hex: "#C8102E" },
      { name: "n°16", desc: "rouge orangé", hex: "#D7442B" },
      { name: "n°20", desc: "rose fuchsia", hex: "#C71585" },
      { name: "n°35", desc: "brun orangé", hex: "#9C4A2F" },
      { name: "n°37 Iris", desc: "prune", hex: "#6B2346" },
    ],
  },
  {
    id: "mac-matte", brand: "MAC", name: "Matte Lipstick", category: "lipstick", finish: "mat",
    shades: [
      { name: "Ruby Woo", desc: "rouge bleuté", hex: "#A6192E" },
      { name: "Russian Red", desc: "rouge profond", hex: "#9B1B30" },
      { name: "Chili", desc: "rouge brique", hex: "#A0412D" },
      { name: "Velvet Teddy", desc: "nude brun", hex: "#A86F5F" },
      { name: "Mehr", desc: "rose mauve", hex: "#B5636E" },
      { name: "Diva", desc: "bordeaux", hex: "#6E1E2B" },
    ],
  },
  {
    id: "maybelline-matte-ink", brand: "Maybelline", name: "SuperStay Matte Ink",
    category: "lipstick", finish: "mat",
    shades: [
      { name: "15 Lover", desc: "rose nude", hex: "#C07A7A" },
      { name: "65 Seductress", desc: "nude rosé", hex: "#B26E6A" },
      { name: "20 Pioneer", desc: "rouge", hex: "#B11B2A" },
      { name: "80 Ruler", desc: "rouge brun", hex: "#7A2A2C" },
    ],
  },
  {
    id: "kiko-lipstick", brand: "KIKO Milano", name: "Rouge à lèvres", category: "lipstick", finish: "satin",
    shades: [
      { name: "Rose poudré", desc: "rose poudré", hex: "#C98A8F", indicative: true },
      { name: "Corail", desc: "corail", hex: "#E0604F", indicative: true },
      { name: "Rouge cerise", desc: "rouge cerise", hex: "#B3122E", indicative: true },
      { name: "Prune", desc: "prune", hex: "#6F2A45", indicative: true },
    ],
  },
  {
    id: "essence-gloss", brand: "Essence", name: "Lip Gloss", category: "lipstick", finish: "gloss",
    shades: [
      { name: "Nude", desc: "nude transparent", hex: "#C8907F", indicative: true },
      { name: "Rose", desc: "rose brillant", hex: "#D9668A", indicative: true },
      { name: "Berry", desc: "baie", hex: "#8E2D4E", indicative: true },
    ],
  },
  {
    id: "yves-rocher-lipstick", brand: "Yves Rocher", name: "Rouge à lèvres", category: "lipstick", finish: "satin",
    shades: [
      { name: "Bois de rose", desc: "bois de rose", hex: "#A8636A", indicative: true },
      { name: "Rouge", desc: "rouge classique", hex: "#B71C2C", indicative: true },
      { name: "Framboise", desc: "framboise", hex: "#B02A5B", indicative: true },
    ],
  },
  {
    id: "flormar-lipstick", brand: "Flormar", name: "Rouge à lèvres", category: "lipstick", finish: "satin",
    shades: [
      { name: "Nude", desc: "nude caramel", hex: "#B07A63", indicative: true },
      { name: "Rose", desc: "rose vif", hex: "#D0476E", indicative: true },
      { name: "Rouge", desc: "rouge", hex: "#BE1E2D", indicative: true },
    ],
  },

  // --------------------------------------------------------------------- BLUSH
  {
    id: "doris-tint", brand: "Doris", tunisian: true, name: "Tint lèvres & joues",
    category: "blush", finish: "satin",
    shades: [
      { name: "Rouge", desc: "rouge transparent", hex: "#C8323C" },
      { name: "Corail", desc: "corail", hex: "#F0705A" },
    ],
  },
  {
    id: "mac-blush", brand: "MAC", name: "Powder Blush", category: "blush", finish: "mat",
    shades: [
      { name: "Melba", desc: "corail doux", hex: "#E58F7E" },
      { name: "Fleur Power", desc: "rose chaud", hex: "#D46F7F" },
      { name: "Mocha", desc: "brun rosé", hex: "#B5776E" },
    ],
  },
  {
    id: "maybelline-fitme-blush", brand: "Maybelline", name: "Fit Me Blush", category: "blush", finish: "mat",
    shades: [
      { name: "25 Pink", desc: "rose", hex: "#E48A9B" },
      { name: "40 Peach", desc: "pêche", hex: "#F29A7C" },
      { name: "50 Wine", desc: "lie de vin", hex: "#9E4152" },
    ],
  },
  {
    id: "kiko-blush", brand: "KIKO Milano", name: "Blush", category: "blush", finish: "satin",
    shades: [
      { name: "Pêche", desc: "pêche", hex: "#EE9A80", indicative: true },
      { name: "Rose", desc: "rose", hex: "#E07D95", indicative: true },
      { name: "Terracotta", desc: "terracotta", hex: "#B9604A", indicative: true },
    ],
  },
  {
    id: "essence-blush", brand: "Essence", name: "Blush", category: "blush", finish: "mat",
    shades: [
      { name: "Rose bonbon", desc: "rose bonbon", hex: "#EC8FA6", indicative: true },
      { name: "Corail", desc: "corail", hex: "#F08070", indicative: true },
    ],
  },
  {
    id: "flormar-blush", brand: "Flormar", name: "Blush-On", category: "blush", finish: "satin",
    shades: [
      { name: "Abricot", desc: "abricot", hex: "#EB9B74", indicative: true },
      { name: "Prune", desc: "prune douce", hex: "#9C4E63", indicative: true },
    ],
  },

  // ---------------------------------------------------------------- FOUNDATION
  {
    id: "doris-bb", brand: "Doris", tunisian: true, name: "BB Cream", category: "foundation", finish: "satin",
    shades: [
      { name: "Rose", desc: "teinte rosée claire", hex: "#E8B9A6" },
      { name: "Beige", desc: "beige clair", hex: "#D9A982" },
    ],
  },
  {
    id: "maybelline-fitme", brand: "Maybelline", name: "Fit Me Matte + Poreless",
    category: "foundation", finish: "mat",
    shades: [
      { name: "110 Porcelain", desc: "très clair", hex: "#F1D1B8" },
      { name: "120 Classic Ivory", desc: "clair", hex: "#E9C3A4" },
      { name: "128 Warm Nude", desc: "clair chaud", hex: "#DDB08A" },
      { name: "220 Natural Beige", desc: "moyen clair", hex: "#D3A47C" },
      { name: "310 Sun Beige", desc: "moyen", hex: "#C18E62" },
      { name: "330 Toffee", desc: "mat / doré", hex: "#A8714A" },
      { name: "355 Coconut", desc: "foncé", hex: "#8C5A3B" },
      { name: "360 Mocha", desc: "très foncé", hex: "#6E4430" },
    ],
  },
  {
    id: "mac-studio-fix", brand: "MAC", name: "Studio Fix Fluid", category: "foundation", finish: "mat",
    shades: [
      { name: "NC15", desc: "très clair", hex: "#EFCFAE" },
      { name: "NC25", desc: "clair", hex: "#E3B88E" },
      { name: "NC35", desc: "moyen", hex: "#D3A273" },
      { name: "NC42", desc: "moyen doré", hex: "#BF8A5E" },
      { name: "NC50", desc: "foncé doré", hex: "#9C6B45" },
      { name: "NW45", desc: "foncé", hex: "#8B5A44" },
      { name: "NW55", desc: "très foncé", hex: "#5E3A2B" },
    ],
  },
  {
    id: "essence-foundation", brand: "Essence", name: "Fond de teint", category: "foundation", finish: "satin",
    shades: [
      { name: "Clair", desc: "clair", hex: "#EBC6A6", indicative: true },
      { name: "Moyen", desc: "moyen", hex: "#C99A6E", indicative: true },
      { name: "Foncé", desc: "foncé", hex: "#87573A", indicative: true },
    ],
  },

  // ----------------------------------------------------------------- CONCEALER
  {
    id: "doris-concealer", brand: "Doris", tunisian: true, name: "Concealer", category: "concealer", finish: "satin",
    shades: [
      { name: "01", desc: "clair (teinte estimée)", hex: "#EBC9AE", indicative: true },
      { name: "03", desc: "moyen (teinte estimée)", hex: "#D2A27C", indicative: true },
    ],
  },
  {
    id: "mac-concealer", brand: "MAC", name: "Studio Fix 24-Hour Concealer", category: "concealer", finish: "mat",
    shades: [
      { name: "NC15", desc: "très clair", hex: "#F0D3B4" },
      { name: "NC25", desc: "clair", hex: "#E6BD95" },
      { name: "NC35", desc: "moyen", hex: "#D6A77A" },
      { name: "NC45", desc: "foncé", hex: "#B07D52" },
      { name: "NW55", desc: "très foncé", hex: "#6A4330" },
    ],
  },
  {
    id: "maybelline-eraser", brand: "Maybelline", name: "Instant Anti-Age Eraser",
    category: "concealer", finish: "satin",
    shades: [
      { name: "00 Ivory", desc: "très clair", hex: "#F2D6BE" },
      { name: "120 Light", desc: "clair", hex: "#E8C3A0" },
      { name: "130 Medium", desc: "moyen", hex: "#D4A57D" },
      { name: "140 Honey", desc: "doré", hex: "#BD8A5E" },
    ],
  },
  {
    id: "essence-concealer", brand: "Essence", name: "Camouflage Concealer", category: "concealer", finish: "mat",
    shades: [
      { name: "Clair", desc: "clair", hex: "#EFCCAD", indicative: true },
      { name: "Moyen", desc: "moyen", hex: "#CFA077", indicative: true },
      { name: "Foncé", desc: "foncé", hex: "#8F5F40", indicative: true },
    ],
  },
];

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        canopy: {
          950: "#0F241B",
          900: "#18392B",
          800: "#214D3A",
          700: "#2D6A4F",
          100: "#E6EFEA",
          50: "#F3F8F5",
        },
        loam: {
          50: "#FAF8F4",
          100: "#F2EDE4",
          200: "#E3DACB",
          300: "#CFC1AB",
          600: "#7A6A56",
          800: "#473D31",
        },
        terracotta: {
          600: "#B85D3B",
          500: "#CC6E48",
          100: "#FBECE6",
        },
      },
      fontFamily: {
        sans: ["IBM Plex Sans", "Inter", "system-ui", "sans-serif"],
        serif: ["Instrument Serif", "Georgia", "serif"],
        mono: ["IBM Plex Mono", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};

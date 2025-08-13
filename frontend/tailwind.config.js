import typography from '@tailwindcss/typography'

/**** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{js,jsx,ts,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        primary: '#0ea5e9',
        accent: '#22c55e',
        muted: '#64748b'
      }
    },
  },
  plugins: [typography],
} 
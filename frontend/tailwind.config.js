/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ivory: {
          50: '#FFFDF9',
          100: '#F7F2EA',
          200: '#EFE7DA',
          300: '#E5D9C7',
          400: '#D6C5AE',
        },
        walnut: {
          200: '#DFD3C2',
          300: '#CBB9A3',
          400: '#AE967D',
          500: '#8B6F54',
          600: '#73563D',
        },
        espresso: {
          500: '#85705F',
          600: '#6B5646',
          700: '#5A4638',
          800: '#4A3322',
          900: '#241911',
        },
        sage: {
          50: '#EBF4EF',
          200: '#BDD9CC',
          600: '#2B5E49',
          800: '#1F4737',
        },
        ochre: {
          50: '#FCF3E3',
          200: '#E8CC9B',
          600: '#A86B19',
          800: '#7A4B0E',
        },
        terracotta: {
          50: '#FCEFED',
          200: '#E8BDB5',
          600: '#B2432F',
          800: '#842D1E',
        },
        cocoa: {
          50: '#F4EBE4',
          200: '#D8C1B2',
          600: '#6B4735',
          800: '#4F3224',
        },
      },
      fontFamily: {
        display: ['"Fraunces"', '"Plus Jakarta Sans"', 'Georgia', 'serif'],
        sans: ['"Plus Jakarta Sans"', '"Inter"', '"Noto Sans Arabic"', '"Noto Sans Devanagari"', '"Noto Sans Telugu"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        ivory: '0 1px 2px rgba(36, 25, 17, 0.04), 0 8px 24px -12px rgba(36, 25, 17, 0.08)',
        'ivory-lg': '0 4px 12px rgba(36, 25, 17, 0.05), 0 18px 40px -18px rgba(36, 25, 17, 0.14)',
      },
    },
  },
  plugins: [],
};

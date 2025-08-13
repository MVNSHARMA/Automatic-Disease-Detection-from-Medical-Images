import { Link, NavLink } from 'react-router-dom'

export default function Navbar() {
  const active = 'text-primary font-semibold'
  const inactive = 'text-slate-600 hover:text-slate-900'
  return (
    <header className="bg-white border-b border-slate-200">
      <div className="max-w-5xl mx-auto px-4 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2">
          <div className="w-8 h-8 rounded bg-primary/10 flex items-center justify-center">
            <span className="text-primary font-bold">AI</span>
          </div>
          <span className="font-semibold">Disease Detection</span>
        </Link>
        <nav className="flex items-center gap-6 text-sm">
          <NavLink to="/" end className={({isActive}) => isActive ? active : inactive}>Upload</NavLink>
          <NavLink to="/history" className={({isActive}) => isActive ? active : inactive}>History</NavLink>
          <NavLink to="/datasets" className={({isActive}) => isActive ? active : inactive}>Datasets</NavLink>
          <NavLink to="/about" className={({isActive}) => isActive ? active : inactive}>About</NavLink>
        </nav>
      </div>
    </header>
  )
} 
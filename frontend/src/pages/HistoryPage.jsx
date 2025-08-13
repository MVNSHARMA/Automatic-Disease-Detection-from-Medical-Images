import History from '../components/History'

export default function HistoryPage() {
  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">History</h1>
        <p className="text-muted mt-1">Analyses during your current browser session.</p>
      </div>
      <History />
    </section>
  )
} 
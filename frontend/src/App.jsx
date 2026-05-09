import React, { useState, useEffect } from 'react';
import { Search, X, Loader2, Info, ChevronRight } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const App = () => {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState('TF-IDF + Cosine Similarity');
  const [category, setCategory] = useState('All');
  const [categories, setCategories] = useState(['All']);
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [stats, setStats] = useState(null);

  useEffect(() => {
    fetch('http://localhost:8000/api/categories')
      .then(res => res.json())
      .then(data => setCategories(data))
      .catch(err => console.error('Error fetching categories:', err));
  }, []);

  const handleSearch = async (e) => {
    if (e) e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    try {
      const response = await fetch(
        `http://localhost:8000/api/search?q=${encodeURIComponent(query)}&mode=${mode}&category=${category}`
      );
      const data = await response.json();
      setResults(data.results);
      setStats({ count: data.count, time: data.time || 0 });
    } catch (err) {
      console.error('Search error:', err);
    } finally {
      setLoading(false);
    }
  };

  const openDocument = async (docId) => {
    try {
      const response = await fetch(`http://localhost:8000/api/document/${docId}`);
      const data = await response.json();
      setSelectedDoc(data);
    } catch (err) {
      console.error('Error fetching document:', err);
    }
  };

  return (
    <div className="container">
      <header className="search-header animate-fade-in">
        <h1>Comprehensive Search</h1>
        <p>Advanced Retrieval Engine with Multi-Model Intelligence</p>
      </header>

      <div className="search-container glass animate-fade-in" style={{ padding: '2rem' }}>
        <form onSubmit={handleSearch}>
          <div className="input-group" style={{ gap: '1rem' }}>
            <Search className="search-icon" size={20} />
            <input
              type="text"
              className="search-input"
              style={{ flex: 1 }}
              placeholder="Search across documents..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button type="submit" className="search-button">
              Search
            </button>
          </div>

          <div className="controls-row" style={{ marginTop: '1.5rem' }}>
            <div className="model-selector">
              {['Term-Document Matrix', 'Inverted Index', 'TF-IDF + Cosine Similarity'].map((m) => (
                <div
                  key={m}
                  className={`model-option ${mode === m ? 'active' : ''}`}
                  onClick={() => setMode(m)}
                >
                  {m}
                </div>
              ))}
            </div>

            <select
              className="category-select"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              {categories.map((cat) => (
                <option key={cat} value={cat}>{cat}</option>
              ))}
            </select>
          </div>
        </form>
      </div>

      <div className="results-info animate-fade-in" style={{ marginBottom: '1.5rem', color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
        {loading ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Loader2 className="animate-spin" size={16} />
            Searching through neural patterns...
          </div>
        ) : stats ? (
          `Found ${stats.count} relevant documents for "${query}" using ${mode}`
        ) : (
          "Enter a query to begin exploration"
        )}
      </div>

      <div className="results-grid">
        <AnimatePresence>
          {results.map((result, index) => (
            <motion.div
              key={result.id}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ delay: index * 0.05 }}
              className="result-card glass"
              onClick={() => openDocument(result.id)}
            >
              <div className="badge">{result.category}</div>
              <p className="excerpt">{result.excerpt}</p>
              <div style={{ marginTop: 'auto', display: 'flex', justifyContent: 'flex-end', color: 'var(--accent-primary)' }}>
                <ChevronRight size={18} />
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>

      {results.length === 0 && !loading && query && (
        <div className="animate-fade-in" style={{ textAlign: 'center', padding: '4rem', color: 'var(--text-secondary)' }}>
          <Info size={48} style={{ marginBottom: '1rem', opacity: 0.3 }} />
          <h3>No matches found</h3>
          <p>Try adjusting your query or switching models.</p>
        </div>
      )}

      <AnimatePresence>
        {selectedDoc && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="modal-overlay"
            onClick={() => setSelectedDoc(null)}
          >
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              className="modal-content glass"
              onClick={(e) => e.stopPropagation()}
            >
              <button className="close-button" onClick={() => setSelectedDoc(null)}>
                <X size={20} />
              </button>
              <div className="badge" style={{ marginBottom: '1rem' }}>{selectedDoc.category}</div>
              <h2 style={{ fontSize: '1.5rem', marginBottom: '1rem' }}>Document View</h2>
              <div className="full-content">{selectedDoc.content}</div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default App;

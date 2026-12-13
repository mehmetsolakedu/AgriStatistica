"""Agrista GUI tema sistemi — açık ve koyu QSS temaları."""

ACCENT = "#2E86AB"
ACCENT_HOVER = "#236B8E"

LIGHT_QSS = f"""
QMainWindow, QDialog {{ background: #f7f9fa; color: #1b1b1b; }}
QWidget {{ color: #1b1b1b; }}
QMenuBar {{ background: #ffffff; color: #1b1b1b; border-bottom: 1px solid #dfe3e8; }}
QMenuBar::item {{ padding: 4px 10px; }}
QMenuBar::item:selected {{ background: {ACCENT}; color: white; border-radius: 3px; }}
QMenu {{ background: #ffffff; color: #1b1b1b; border: 1px solid #d0d7de; }}
QMenu::item {{ padding: 5px 22px 5px 14px; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::item:disabled {{ color: #9aa0a6; }}
QToolBar {{ background: #ffffff; border-bottom: 1px solid #dfe3e8; spacing: 6px; padding: 4px; }}
QToolButton {{ background: transparent; color: #1b1b1b; padding: 4px 10px; border-radius: 4px; }}
QToolButton:hover {{ background: #e8f1f5; }}
QTableView {{ background: #ffffff; alternate-background-color: #f4f7f9;
             color: #1b1b1b; gridline-color: #dfe3e8;
             selection-background-color: #d6ebf5; selection-color: #1b1b1b; }}
QTableCornerButton::section {{ background: #eef2f5; border: none;
                               border-right: 1px solid #dfe3e8;
                               border-bottom: 1px solid #dfe3e8; }}
QHeaderView::section {{ background: #eef2f5; color: #1b1b1b; padding: 4px 6px;
                       border: none; border-right: 1px solid #dfe3e8;
                       border-bottom: 1px solid #dfe3e8; font-weight: 600; }}
QTextEdit, QPlainTextEdit {{ background: #ffffff; color: #1b1b1b;
                            border: 1px solid #dfe3e8; }}
QTabWidget::pane {{ border: 1px solid #dfe3e8; background: #ffffff; }}
QTabBar::tab {{ background: #eef2f5; color: #333333; padding: 6px 14px;
               border: 1px solid #dfe3e8; border-bottom: none; }}
QTabBar::tab:selected {{ background: #ffffff; color: {ACCENT}; font-weight: 600; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget {{
    background: #ffffff; color: #1b1b1b; border: 1px solid #c9d1d9;
    border-radius: 4px; padding: 3px 6px;
}}
QPushButton {{ background: {ACCENT}; color: white; border: none;
              border-radius: 4px; padding: 6px 14px; font-weight: 500; }}
QPushButton:hover {{ background: {ACCENT_HOVER}; }}
QPushButton:disabled {{ background: #b0bec5; color: #eceff1; }}
QStatusBar {{ background: #eef2f4; color: #333333; border-top: 1px solid #dfe3e8; }}
"""

DARK_QSS = f"""
QMainWindow, QDialog {{ background: #1e1e1e; color: #e0e0e0; }}
QWidget {{ color: #e0e0e0; }}
QMenuBar {{ background: #252526; color: #e0e0e0; border-bottom: 1px solid #333333; }}
QMenuBar::item {{ padding: 4px 10px; }}
QMenuBar::item:selected {{ background: {ACCENT}; color: white; border-radius: 3px; }}
QMenu {{ background: #2d2d30; color: #e0e0e0; border: 1px solid #444444; }}
QMenu::item {{ padding: 5px 22px 5px 14px; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::item:disabled {{ color: #6f6f6f; }}
QToolBar {{ background: #252526; border-bottom: 1px solid #333333; spacing: 6px; padding: 4px; }}
QToolButton {{ background: transparent; color: #e0e0e0; padding: 4px 10px; border-radius: 4px; }}
QToolButton:hover {{ background: #333842; }}
QTableView {{ background: #1e1e1e; alternate-background-color: #252528;
             color: #e0e0e0; gridline-color: #333333;
             selection-background-color: #264f78; selection-color: #ffffff; }}
QTableCornerButton::section {{ background: #2d2d30; border: none;
                               border-right: 1px solid #3e3e42;
                               border-bottom: 1px solid #3e3e42; }}
QHeaderView::section {{ background: #2d2d30; color: #e0e0e0; padding: 4px 6px;
                       border: none; border-right: 1px solid #3e3e42;
                       border-bottom: 1px solid #3e3e42; font-weight: 600; }}
QTextEdit, QPlainTextEdit {{ background: #252526; color: #e0e0e0;
                            border: 1px solid #3c3c3c; }}
QTabWidget::pane {{ border: 1px solid #333333; background: #1e1e1e; }}
QTabBar::tab {{ background: #2d2d30; color: #cccccc; padding: 6px 14px;
               border: 1px solid #3c3c3c; border-bottom: none; }}
QTabBar::tab:selected {{ background: #1e1e1e; color: #4fc3f7; font-weight: 600; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget {{
    background: #2d2d30; color: #e0e0e0; border: 1px solid #4a4a4f;
    border-radius: 4px; padding: 3px 6px;
}}
QComboBox QAbstractItemView {{ background: #2d2d30; color: #e0e0e0;
                               selection-background-color: {ACCENT}; }}
QPushButton {{ background: {ACCENT}; color: white; border: none;
              border-radius: 4px; padding: 6px 14px; font-weight: 500; }}
QPushButton:hover {{ background: {ACCENT_HOVER}; }}
QPushButton:disabled {{ background: #455a64; color: #90a4ae; }}
QStatusBar {{ background: #252526; color: #e0e0e0; border-top: 1px solid #333333; }}
"""


def tema_qss(ad: str) -> str:
    """Tema adı → QSS metni."""
    temalar = {"açık": LIGHT_QSS, "koyu": DARK_QSS}
    if ad not in temalar:
        raise ValueError(f"Bilinmeyen tema: {ad}")
    return temalar[ad]

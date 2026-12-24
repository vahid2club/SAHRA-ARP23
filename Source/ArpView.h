// Arpeggiator editor: rows are +/- semitone offsets from the arp note (not fixed pitches)
struct ArpView : Component, Timer
{
    enum Tool { Draw, Paint, Select, Mute, Erase };
    struct N { int step, len, off; bool mute, sel; };

    static constexpr int BAR = 32, MAP = 34, RULER = 18, LANE = 76, LEFT = 44;
    Arp& a;
    TextButton btn[10];
    std::vector<N> notes, before;
    Tool tool = Draw;
    int zoom = 1, first = 0, top = 8, action = 0, hit = -1, startStep = 0, startOff = 0;
    bool locked = false;
    int laneMode = 0;   // 0 velocity, 1 pan, 2 slide
    bool slideOn = false;
    Rectangle<int> band;

    ArpView(Arp& p) : a(p)
    {
        for (int i = 0; i < 10; ++i)
        {
            addAndMakeVisible(btn[i]);
            btn[i].onClick = [this, i]
            {
                if (i < 5) tool = (Tool) i;
                else if (i == 5 && !locked) duplicate();
                else if (i == 6) locked = !locked;
                else if (i == 7) zoom = jmax(1, zoom / 2);
                else if (i == 8) zoom = jmin(8, zoom * 2);
                else if (i == 9) { zoom = 1; first = 0; top = 8; }
                sync(); repaint();
            };
        }
        setWantsKeyboardFocus(true);
        sync(); startTimerHz(30);
    }
    void sync()
    {
        const char* n[] = { "Draw", "Paint", "Select", "Mute", "Erase", "Duplicate", "Lock" };
        for (int i = 0; i < 7; ++i) btn[i].setButtonText(tr(n[i]));
        btn[7].setButtonText(String::fromUTF8("\xe2\x88\x92")); btn[8].setButtonText("+"); btn[9].setButtonText(tr("Fit"));
        for (int i = 0; i < 5; ++i) btn[i].setToggleState(tool == i, dontSendNotification);
        btn[6].setToggleState(locked, dontSendNotification);
    }
    void timerCallback() override { if (isVisible()) repaint(); }

    // ---- pattern <-> note list
    static uint64 bitOf(int off) { return Arp::bit(off + 24); }
    void load()
    {
        notes.clear();
        for (int off = -24; off <= 24; ++off)
            for (int s = 0; s < STEPS; ++s)
            {
                if (!(a.aon[s].load() & bitOf(off))) continue;
                if ((a.atie[s].load() & bitOf(off)) && !notes.empty() && notes.back().off == off && notes.back().step + notes.back().len == s)
                    ++notes.back().len;
                else notes.push_back({ s, 1, off, (a.amute[s].load() & bitOf(off)) != 0, false });
            }
    }
    void store()   // later notes win where they overlap
    {
        uint64 on[STEPS] {}, tie[STEPS] {}, mute[STEPS] {};
        for (auto& n : notes)
            for (int k = 0; k < n.len && n.step + k < STEPS; ++k)
            {
                const uint64 b = bitOf(n.off);
                auto &o = on[n.step + k], &t = tie[n.step + k], &m = mute[n.step + k];
                o |= b;
                t = k ? (t | b) : (t & ~b);
                m = n.mute ? (m | b) : (m & ~b);
            }
        for (int s = 0; s < STEPS; ++s) { a.aon[s] = on[s]; a.atie[s] = tie[s]; a.amute[s] = mute[s]; }
    }
    void duplicate()   // copy the selection (or everything) right after itself
    {
        load(); restoreSelection();
        const bool any = std::any_of(notes.begin(), notes.end(), [](const N& n) { return n.sel; });
        int lo = any ? STEPS : 0, hi = any ? 0 : a.get("length");
        if (any) for (auto& n : notes) if (n.sel) { lo = jmin(lo, n.step); hi = jmax(hi, n.step + n.len); }
        std::vector<N> add;
        for (auto& n : notes) if ((!any || n.sel) && n.step >= lo && n.step + hi - lo < STEPS)
        { auto c = n; c.step += hi - lo; c.sel = any; add.push_back(c); n.sel = false; }
        notes.insert(notes.end(), add.begin(), add.end());
        store(); remember();
        const int end = jmin(STEPS, hi + hi - lo);
        if (end > a.get("length"))
            if (auto* q = a.params.getParameter("length")) q->setValueNotifyingHost(q->convertTo0to1((float) end));
    }
    std::vector<std::pair<int, int>> selected;   // (step, off) pairs, kept between gestures
    void remember() { selected.clear(); for (auto& n : notes) if (n.sel) selected.push_back({ n.step, n.off }); }
    void restoreSelection() { for (auto& n : notes) n.sel = std::find(selected.begin(), selected.end(), std::make_pair(n.step, n.off)) != selected.end(); }

    // ---- geometry
    int length() const { return jmax(1, a.get("length")); }
    int shown() const { return jmax(4, (length() + zoom - 1) / zoom); }
    Rectangle<int> mapArea() const { return { LEFT, BAR, getWidth() - LEFT - 4, MAP }; }
    Rectangle<int> grid() const { return { LEFT, BAR + MAP + RULER, getWidth() - LEFT - 4, getHeight() - BAR - MAP - RULER - LANE - 4 }; }
    Rectangle<int> lane() const { auto g = grid(); return { g.getX(), g.getBottom(), g.getWidth(), LANE }; }
    int visibleRows() const { return jlimit(9, 25, grid().getHeight() / 22); }
    // same timing as playback: follows the MIDI grid when one is loaded, even steps otherwise
    double timeOf(int k) const { return a.stepStart(k, speedLen[a.get("speed")], 0.0); }
    double viewSpan() const { return jmax(0.001, timeOf(first + shown()) - timeOf(first)); }
    float ch() const { return grid().getHeight() / (float) visibleRows(); }
    float xOf(int s) const { return grid().getX() + (float) (grid().getWidth() * (timeOf(s) - timeOf(first)) / viewSpan()); }
    float wOf(int s, int n = 1) const { return xOf(s + n) - xOf(s); }
    float yOf(int off) const { return grid().getY() + (top - off) * ch(); }
    int stepAt(int x) const { int k = 0; while (k + 1 < length() && xOf(k + 1) <= x) ++k; return k; }
    int offAt(int y) const { return jlimit(-24, 24, top - (int) std::floor((y - grid().getY()) / ch())); }
    Rectangle<float> rectOf(const N& n) const { return { xOf(n.step) + 1, yOf(n.off) + 2, wOf(n.step, n.len) - 2, ch() - 4 }; }
    int noteAt(Point<int> p) const
    {
        for (int i = (int) notes.size(); --i >= 0;) if (rectOf(notes[(size_t) i]).contains(p.toFloat())) return i;
        return -1;
    }
    void clampView() { first = jlimit(0, jmax(0, length() - shown()), first); top = jlimit(-24 + visibleRows() - 1, 24, top); }

    void resized() override
    {
        const int w[] = { 62, 62, 66, 60, 62, 86, 62, 30, 30, 46 };
        int x = 4;
        for (int i = 0; i < 10; ++i)
        {
            if (i == 7) x = getWidth() - 116;
            btn[i].setBounds(x, 2, w[i], BAR - 6); x += w[i] + (i == 4 ? 16 : 3);
        }
        top = visibleRows() / 2;
    }

    void paint(Graphics& g) override
    {
        clampView(); load(); restoreSelection();
        const auto gr = grid(); const auto map = mapArea(); const auto ln = lane();
        const int len = length(), now = a.playStep.load(), m = a.get("meter");
        const double bar = meterNum[m] * 4.0 / meterDen[m];
        const int perBeat = jmax(1, roundToInt(4.0 / meterDen[m] / speedLen[a.get("speed")]));
        const int perBar = jmax(1, roundToInt(bar / speedLen[a.get("speed")]));
        g.fillAll(bg);

        // overview
        const double total = jmax(0.001, timeOf(len));
        auto mapX = [&](int k) { return map.getX() + (float) (map.getWidth() * timeOf(k) / total); };
        g.setColour(line); g.fillRoundedRectangle(map.toFloat(), 4);
        for (auto& n : notes) if (n.step < len)
        {
            g.setColour(noteCol.withAlpha(n.mute ? 0.3f : 0.9f));
            g.fillRect(mapX(n.step), map.getCentreY() - n.off * (MAP - 6) / 50.0f,
                       mapX(jmin(len, n.step + n.len)) - mapX(n.step) - 1, 2.0f);
        }
        g.setColour(text.withAlpha(0.35f));
        g.drawRoundedRectangle(mapX(first), (float) map.getY() + 1,
                               mapX(jmin(len, first + shown())) - mapX(first), MAP - 2.0f, 4, 1.0f);

        // rows: the highlighted one is offset 0
        for (int off = top; off > top - visibleRows(); --off)
        {
            const float y = yOf(off);
            g.setColour(off == 0 ? panel.brighter(0.16f) : (off & 1) ? panel.withMultipliedBrightness(0.72f) : panel.withMultipliedBrightness(0.9f));
            g.fillRect((float) gr.getX(), y, (float) gr.getWidth(), ch() - 0.5f);
            g.setColour(off == 0 ? noteCol : dim); g.setFont(uiFont(11.0f, off % 12 == 0));
            g.drawText((off > 0 ? "+" : "") + String(off), 0, (int) y, LEFT - 8, (int) ch(), Justification::centredRight);
        }
        const int ry = gr.getY() - RULER;
        g.setColour(noteCol.withAlpha(0.22f)); g.fillRect((float) gr.getX(), ry + 10.0f, jmin((float) gr.getWidth(), xOf(len) - gr.getX()), 8.0f);
        for (int s = first; s <= first + shown(); ++s)
        {
            const float x = xOf(s);
            if (x > gr.getRight() + 0.5f) break;
            const bool midiGrid = a.gCount.load() > 0;
            // first step inside a new bar / beat (small tolerance for hand-played grids)
            auto starts = [&](double unit) { return s == 0 || std::floor((timeOf(s) + 0.04) / unit) != std::floor((timeOf(s - 1) + 0.04) / unit); };
            const bool isBar = midiGrid ? starts(bar) : s % perBar == 0;
            const bool isBeat = midiGrid ? starts(4.0 / meterDen[m]) : s % perBeat == 0;
            g.setColour(isBar ? text.withAlpha(0.3f) : isBeat ? text.withAlpha(0.14f) : Colours::black.withAlpha(0.45f));
            g.fillRect(x, (float) gr.getY(), 1.0f, (float) (gr.getHeight() + LANE));
            if (isBar && s < len)
            {
                g.setColour(noteCol); g.fillRect(x, (float) ry, 2.0f, (float) RULER);
                g.setFont(uiFont(11.0f, true)); g.drawText(String(midiGrid ? (int) std::floor((timeOf(s) + 0.04) / bar) + 1 : s / perBar + 1), (int) x + 5, ry - 2, 40, 13, Justification::centredLeft);
            }
        }
        if (now >= first && now < first + shown())
        { g.setColour(accent.withAlpha(0.16f)); g.fillRect(xOf(now), (float) gr.getY(), wOf(now), (float) (gr.getHeight() + LANE)); }
        if (xOf(len) < gr.getRight())
        { g.setColour(Colours::black.withAlpha(0.45f)); g.fillRect(xOf(len), (float) gr.getY(), gr.getRight() - xOf(len), (float) (gr.getHeight() + LANE)); }

        {
            Graphics::ScopedSaveState keep(g);
            g.reduceClipRegion(gr);
            for (auto& n : notes)
            {
                const auto r = rectOf(n);
                g.setColour(n.mute ? dim.withAlpha(0.35f) : noteCol); g.fillRoundedRectangle(r, 3);
                g.setColour(Colours::black.withAlpha(0.35f));   // velocity bar inside the note
                g.fillRect(r.getX() + 3, r.getBottom() - 4, (r.getWidth() - 6) * a.vel[n.step].load() / 127.0f, 2.0f);
                if (n.sel) { g.setColour(Colours::white); g.drawRoundedRectangle(r, 3, 1.8f); }
                if (n.off != 0)
                { g.setColour(Colours::black.withAlpha(0.8f)); g.setFont(uiFont(11.0f, true)); g.drawText((n.off > 0 ? "+" : "") + String(n.off), r.reduced(4, 0), Justification::centredLeft); }
            }
        }
        // velocity stems
        {
            Graphics::ScopedSaveState keep(g);
            g.reduceClipRegion(ln);
            for (auto& n : notes)
            {
                const float x = xOf(n.step) + 2, base = ln.getBottom() - 4.0f, mid = ln.getCentreY();
                g.setColour(noteCol.withAlpha(n.mute ? 0.3f : 1.0f));
                if (laneMode == 2)
                {
                    const bool on = a.slide[n.step].load() != 0;
                    const Rectangle<float> box(x, mid - 9, jmax(8.0f, wOf(n.step) - 4), 18.0f);
                    if (on) g.fillRoundedRectangle(box, 3); else g.drawRoundedRectangle(box, 3, 1.0f);
                    continue;
                }
                const float y = base - (LANE - 12) * (laneMode ? a.pan[n.step].load() : a.vel[n.step].load()) / 127.0f;
                const float from = laneMode ? mid : base;
                g.fillRect(x, jmin(y, from), 2.5f, std::abs(from - y)); g.fillEllipse(x - 2.5f, y - 3, 7.5f, 7.5f);
                g.setColour(noteCol.withAlpha(0.3f)); g.fillRect(x, y, wOf(n.step, n.len) - 6, 1.0f);
            }
            if (laneMode == 1) { g.setColour(text.withAlpha(0.25f)); g.fillRect((float) ln.getX(), (float) ln.getCentreY(), (float) ln.getWidth(), 1.0f); }
        }
        const char* tabs[] = { "VEL", "PAN", "SLIDE" };
        g.setFont(uiFont(10.0f, true));
        for (int k = 0; k < 3; ++k)
        {
            g.setColour(laneMode == k ? accent : dim);
            g.drawText(tabs[k], 0, ln.getY() + k * LANE / 3, LEFT - 6, LANE / 3, Justification::centredRight);
        }
        if (!band.isEmpty())
        { g.setColour(accent.withAlpha(0.15f)); g.fillRect(band); g.setColour(accent); g.drawRect(band); }
    }

    // ---- gestures: 1 create, 2 resize, 3 move, 4 paint, 5 erase, 6 band, 7 velocity, 8 scroll, 9 mute
    void mouseDown(const MouseEvent& e) override
    {
        grabKeyboardFocus(); action = 0; hit = -1;
        if (mapArea().contains(e.getPosition())) { action = 8; mouseDrag(e); return; }
        if (e.x < LEFT && e.y >= lane().getY() && e.y < lane().getBottom())
        { laneMode = jlimit(0, 2, (e.y - lane().getY()) * 3 / LANE); repaint(); return; }
        if (locked) return;
        if (lane().contains(e.getPosition())) { action = 7; slideOn = !a.slide[stepAt(e.x)].load(); mouseDrag(e); return; }
        if (!grid().contains(e.getPosition())) return;
        load(); restoreSelection();
        hit = noteAt(e.getPosition()); startStep = stepAt(e.x); startOff = offAt(e.y);
        if (tool == Erase || e.mods.isPopupMenu()) { action = 5; mouseDrag(e); return; }
        if (tool == Mute)
        {
            if (hit >= 0) { action = 9; paintMute = !notes[(size_t) hit].mute; mouseDrag(e); }
            return;
        }
        if (tool == Paint) { action = 4; mouseDrag(e); return; }
        if (hit >= 0)
        {
            auto& n = notes[(size_t) hit];
            if (!n.sel) { if (!e.mods.isShiftDown()) for (auto& x : notes) x.sel = false; n.sel = true; }
            const bool edge = e.x > rectOf(n).getRight() - jmin(9.0f, rectOf(n).getWidth() * 0.35f);
            action = edge ? 2 : 3; before = notes; remember(); repaint(); return;
        }
        for (auto& x : notes) x.sel = false;
        remember();
        if (tool == Select) { action = 6; return; }
        notes.push_back({ startStep, 1, startOff, false, false });
        hit = (int) notes.size() - 1; before = notes; action = 1; store(); repaint();
    }
    bool paintMute = false;
    void mouseDrag(const MouseEvent& e) override
    {
        const int s = stepAt(e.x), off = offAt(e.y);
        if (action == 8) { const double t = (e.x - mapArea().getX()) / (double) mapArea().getWidth() * timeOf(length());
            int k = 0; while (k + 1 < length() && timeOf(k + 1) <= t) ++k;
            first = k - shown() / 2; }
        else if (action == 7)
        {
            const int v = jlimit(1, 127, roundToInt((lane().getBottom() - 4 - e.y) * 127.0f / (LANE - 12)));
            if (laneMode == 0) a.vel[s] = v;
            else if (laneMode == 1) a.pan[s] = std::abs(v - 64) < 5 ? 64 : (v == 1 ? 0 : v);   // snaps to centre
            else a.slide[s] = slideOn ? 1 : 0;
        }
        else if (action == 1 || action == 2)
        {
            notes = before;
            auto& n = notes[(size_t) hit];
            n.len = jlimit(1, length() - n.step, s - n.step + 1);
            store();
        }
        else if (action == 3)
        {
            notes = before;
            int ds = s - startStep, dofs = off - startOff;
            for (auto& n : notes) if (n.sel) { ds = jlimit(-n.step, jmax(-n.step, length() - n.step - n.len), ds); dofs = jlimit(-24 - n.off, 24 - n.off, dofs); }
            for (auto& n : notes) if (n.sel) { n.step += ds; n.off += dofs; }
            remember();
            std::stable_partition(notes.begin(), notes.end(), [](const N& n) { return !n.sel; });
            store();
        }
        else if (action == 4)
        {
            if (!grid().contains(e.getPosition())) return;
            load();
            notes.erase(std::remove_if(notes.begin(), notes.end(), [s](const N& n) { return s >= n.step && s < n.step + n.len; }), notes.end());
            notes.push_back({ s, 1, off, false, false }); store();
        }
        else if (action == 5 || action == 9)
        {
            load(); restoreSelection();
            const int i = noteAt(e.getPosition());
            if (i < 0) return;
            if (action == 5) notes.erase(notes.begin() + i); else notes[(size_t) i].mute = paintMute;
            store();
        }
        else if (action == 6)
        {
            band = Rectangle<int>(e.getMouseDownPosition(), e.getPosition()).getIntersection(grid());
            load();
            for (auto& n : notes) n.sel = band.toFloat().intersects(rectOf(n));
            remember();
        }
        repaint();
    }
    void mouseUp(const MouseEvent&) override { action = 0; band = {}; repaint(); }
    void mouseWheelMove(const MouseEvent& e, const MouseWheelDetails& d) override
    {
        const float v = d.deltaY != 0 ? d.deltaY : d.deltaX;
        if (v == 0) return;
        const int step = v > 0 ? 1 : -1;
        if (e.mods.isShiftDown()) first -= step; else top += step;
        clampView(); repaint();
    }
    bool keyPressed(const KeyPress& k) override
    {
        const bool del = k == KeyPress::deleteKey || k == KeyPress::backspaceKey;
        const int move = k == KeyPress::upKey ? 1 : k == KeyPress::downKey ? -1 : 0;
        if (locked || (!del && !move)) return false;
        load(); restoreSelection();
        if (del) notes.erase(std::remove_if(notes.begin(), notes.end(), [](const N& n) { return n.sel; }), notes.end());
        else for (auto& n : notes) if (n.sel) n.off = jlimit(-24, 24, n.off + move);
        store(); remember(); repaint();
        return true;
    }
};

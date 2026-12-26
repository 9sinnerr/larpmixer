#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;
using AC = dsp::IIR::ArrayCoefficients<float>;

struct P { const char* id; const char* name; int mod; float lo, hi, def; const char* choices; };
static const P params[] = {
 {"f1","FRECUENCIA",0,20,250,80,0},{"g1","GANANCIA",0,-15,15,0,0},
 {"f2","FRECUENCIA",0,200,600,300,0},{"g2","GANANCIA",0,-15,15,0,0},
 {"f3","FRECUENCIA",0,500,2000,1000,0},{"g3","GANANCIA",0,-15,15,0,0},
 {"f4","FRECUENCIA",0,1500,6000,3000,0},{"g4","GANANCIA",0,-15,15,0,0},
 {"f5","FRECUENCIA",0,5000,20000,10000,0},{"g5","GANANCIA",0,-15,15,0,0},
 {"hp","PASA ALTOS",0,20,500,20,0},{"lp","PASA BAJOS",0,2000,20000,20000,0},
 {"dsf","FRECUENCIA",1,3000,10000,6000,0},{"dst","UMBRAL",1,-60,0,-30,0},{"dsr","RANGO",1,0,18,8,0},
 {"fin","INPUT",2,0,36,12,0},{"fout","OUTPUT",2,-24,24,-6,0},{"fat","ATAQUE ms",2,.02f,.8f,.2f,0},{"frl","RELEASE ms",2,50,1100,250,0},{"fra","RATIO",2,0,3,0,"4:1,8:1,12:1,20:1"},
 {"opr","REDUCCION",3,0,100,30,0},{"opg","GANANCIA",3,0,24,3,0},{"opm","MODO",3,0,1,0,"COMP,LIMIT"},
 {"dt","UMBRAL",4,-60,0,-18,0},{"dr","RATIO",4,1,20,3,0},{"da","ATAQUE ms",4,.1f,100,10,0},{"dre","RELEASE ms",4,10,1000,120,0},{"dk","KNEE",4,0,24,6,0},{"dg","GANANCIA",4,0,24,0,0},{"dm","MIX %",4,0,100,100,0},
 {"alf","FREC GRAVES",5,0,4,2,"30,50,100,200,400"},{"alg","GRAVES",5,-12,12,0,0},
 {"amf","FREC MEDIOS",5,0,4,2,"400,800,1.5k,3k,5k"},{"amg","MEDIOS",5,-12,12,0,0},
 {"ahf","FREC AGUDOS",5,0,4,2,"5k,7k,10k,12.5k,15k"},{"ahg","AGUDOS",5,-12,12,0,0},{"out","SALIDA",5,-18,18,0,0}};
static const char* mods[] = {"EQ PARAMETRICO","DE-ESSER","COMPRESOR FET","COMPRESOR OPTICO","COMPRESOR DIGITAL","EQ TIPO API"};

static float coef (double ms, double sr) { return (float) std::exp (-1.0 / (ms * .001 * sr)); }
static float follow (float& e, float x, float a, float r) { float c = x > e ? a : r; return e = c * e + (1 - c) * x; }
static float over (float db, float thr, float knee) {
  float d = db - thr;
  if (2 * d <= -knee) return 0;
  if (2 * d >= knee) return d;
  return (d + knee / 2) * (d + knee / 2) / (2 * knee);
}

struct Larp : AudioProcessor {
  AudioProcessorValueTreeState state { *this, nullptr, "s", layout() };
  dsp::IIR::Filter<float> filt[10][2];
  dsp::LinkwitzRileyFilter<float> split;
  float eDs = 0, eF = 0, eFast = 0, eSlow = 0, eD = 0;
  std::atomic<float> meter { 0 };
  double sr = 44100;
  float ring[2048] {}, snap[2048] {};
  int pos = 0;
  std::atomic<bool> ready { false };
  Larp() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())) {}
  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& p : params) {
      if (p.choices) l.add (std::make_unique<AudioParameterChoice> (ParameterID { p.id, 1 }, p.name, StringArray::fromTokens (p.choices, ",", ""), (int) p.def));
      else { NormalisableRange<float> r (p.lo, p.hi, .01f); if (p.lo > 0 && p.hi / p.lo >= 8) r.setSkewForCentre (std::sqrt (p.lo * p.hi));
             l.add (std::make_unique<AudioParameterFloat> (ParameterID { p.id, 1 }, p.name, r, p.def)); }
    }
    for (int m = 0; m < 6; ++m) l.add (std::make_unique<AudioParameterBool> (ParameterID { "on" + String (m), 1 }, mods[m], true));
    return l;
  }
  float v (const char* id) const { return state.getRawParameterValue (id)->load(); }
  bool on (int m) const { return state.getRawParameterValue ("on" + String (m))->load() > .5f; }
  std::array<float, 6> eq (int i) const {
    auto f = [this] (float x) { return jmin (x, (float) sr * .45f); };
    if (i == 0) return AC::makeHighPass (sr, f (v ("hp")));
    if (i == 1) return AC::makeLowPass (sr, f (v ("lp")));
    if (i < 7) { String n (i - 1); return AC::makePeakFilter (sr, f (v (("f" + n).toRawUTF8())), 1.0f, Decibels::decibelsToGain (v (("g" + n).toRawUTF8()))); }
    static const float fr[3][5] = {{30,50,100,200,400},{400,800,1500,3000,5000},{5000,7000,10000,12500,15000}};
    const char* fi[] = {"alf","amf","ahf"}; const char* gi[] = {"alg","amg","ahg"};
    int b = i - 7; float hz = f (fr[b][(int) v (fi[b])]), g = std::round (v (gi[b]) / 2) * 2, lin = Decibels::decibelsToGain (g);
    float q = .5f + std::abs (g) * .12f;
    if (b == 0) return AC::makeLowShelf (sr, hz, .707f, lin);
    if (b == 2) return AC::makeHighShelf (sr, hz, .707f, lin);
    return AC::makePeakFilter (sr, hz, q, lin);
  }
  void update() { for (int i = 0; i < 10; ++i) for (auto& f : filt[i]) *f.coefficients = eq (i); }
  void prepareToPlay (double rate, int block) override {
    sr = rate; update();
    for (auto& a : filt) for (auto& f : a) f.reset();
    split.prepare ({ sr, (uint32) block, 2 });
    eDs = eF = eFast = eSlow = eD = 0;
  }
  void releaseResources() override {}
  bool isBusesLayoutSupported (const BusesLayout& l) const override {
    auto o = l.getMainOutputChannelSet();
    return o == l.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
  }
  void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override {
    ScopedNoDenormals nd;
    update();
    int nc = jmin (2, buf.getNumChannels());
    split.setCutoffFrequency (v ("dsf"));
    bool o[6]; for (int m = 0; m < 6; ++m) o[m] = on (m);
    auto lin = [] (float d) { return Decibels::decibelsToGain (d); };
    auto db = [] (float x) { return Decibels::gainToDecibels (x, -100.f); };
    float dst = v ("dst"), dsr = v ("dsr"), fin = lin (v ("fin")), fout = lin (v ("fout"));
    const float ratios[] = {4, 8, 12, 20}; float fr = ratios[(int) v ("fra")];
    float fa = coef (v ("fat"), sr), frl = coef (v ("frl"), sr);
    float opt = -v ("opr") * .4f, opRatio = v ("opm") > .5f ? 12.f : 3.f, opg = lin (v ("opg"));
    float dt = v ("dt"), dr = v ("dr"), dk = v ("dk"), dg = lin (v ("dg")), dm = v ("dm") / 100;
    float da = coef (v ("da"), sr), dre = coef (v ("dre"), sr), out = lin (v ("out")), peak = 0;
    for (int n = 0; n < buf.getNumSamples(); ++n) {
      float x[2] = {0, 0};
      for (int c = 0; c < nc; ++c) { x[c] = buf.getSample (c, n); if (o[0]) for (int i = 0; i < 7; ++i) x[c] = filt[i][c].processSample (x[c]); }
      auto level = [&] { return jmax (std::abs (x[0]), std::abs (x[1])); };
      if (o[1]) {
        float low[2] = {0, 0}, high[2] = {0, 0};
        for (int c = 0; c < nc; ++c) split.processSample (c, x[c], low[c], high[c]);
        float e = follow (eDs, jmax (std::abs (high[0]), std::abs (high[1])), coef (.5, sr), coef (60, sr));
        float g = lin (-jmin (dsr, jmax (0.f, db (e) - dst)));
        for (int c = 0; c < nc; ++c) x[c] = low[c] + high[c] * g;
      }
      if (o[2]) {
        for (int c = 0; c < nc; ++c) x[c] *= fin;
        float gr = over (db (follow (eF, level(), fa, frl)), -18, 3) * (1 - 1 / fr);
        for (int c = 0; c < nc; ++c) x[c] = std::tanh (x[c] * lin (-gr)) * fout;
      }
      if (o[3]) {
        float in = level();
        float e = jmax (follow (eFast, in, coef (10, sr), coef (60, sr)), follow (eSlow, in, coef (80, sr), coef (1200, sr)));
        float g = lin (-over (db (e), opt, 10) * (1 - 1 / opRatio)) * opg;
        for (int c = 0; c < nc; ++c) x[c] *= g;
      }
      if (o[4]) {
        float g = lin (-over (db (follow (eD, level(), da, dre)), dt, dk) * (1 - 1 / dr)) * dg;
        for (int c = 0; c < nc; ++c) x[c] *= 1 - dm + dm * g;
      }
      for (int c = 0; c < nc; ++c) {
        if (o[5]) { for (int i = 7; i < 10; ++i) x[c] = filt[i][c].processSample (x[c]); x[c] *= out; }
        buf.setSample (c, n, x[c]); peak = jmax (peak, std::abs (x[c]));
      }
      ring[pos++] = nc > 1 ? .5f * (buf.getSample (0, n) + buf.getSample (1, n)) : buf.getSample (0, n);
      if (pos == 2048) { pos = 0; if (! ready.load()) { std::copy (ring, ring + 2048, snap); ready = true; } }
    }
    meter = peak;
  }
  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const String getName() const override { return "larpmixer"; }
  bool acceptsMidi() const override { return false; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 0; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram (int) override {}
  const String getProgramName (int) override { return {}; }
  void changeProgramName (int, const String&) override {}
  void getStateInformation (MemoryBlock& d) override { if (auto x = state.copyState().createXml()) copyXmlToBinary (*x, d); }
  void setStateInformation (const void* d, int s) override { if (auto x = getXmlFromBinary (d, s)) state.replaceState (ValueTree::fromXml (*x)); }
};

static Font font (float h) { return Font (FontOptions ("Bahnschrift", h, Font::plain)); }
static const Colour amber (0xfff0b429), ink (0xfff2f1ea);

struct Look : LookAndFeel_V4 {
  Look() {
    setColour (Slider::textBoxTextColourId, ink); setColour (Slider::textBoxOutlineColourId, Colours::transparentBlack);
    setColour (TextButton::buttonColourId, Colour (0xff2b2b28)); setColour (TextButton::buttonOnColourId, Colour (0xff8a6a14));
  }
  void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
    float d = (float) jmin (w, h) - 12; auto r = Rectangle<float> (d, d).withCentre ({ x + w / 2.f, y + h / 2.f });
    auto c = r.getCentre(); float a = a0 + pos * (a1 - a0), rad = d / 2;
    g.setColour (Colours::black.withAlpha (.5f)); g.fillEllipse (r.translated (3, 7));
    g.setGradientFill ({ Colour (0xff77776f), c.x, r.getY(), Colour (0xff0a0a09), c.x, r.getBottom(), false }); g.fillEllipse (r);
    g.setColour (Colours::black.withAlpha (.6f));
    for (int i = 0; i < 36; ++i) { float t = a + i * MathConstants<float>::twoPi / 36;
      g.drawLine ({ c.getPointOnCircumference (rad * .82f, t), c.getPointOnCircumference (rad * .98f, t) }, 1.5f); }
    auto cap = r.reduced (d * .13f).translated (0, -3);
    g.setGradientFill ({ Colour (0xffd8d7cd), cap.getX() + cap.getWidth() * .3f, cap.getY(), Colour (0xff24241f), cap.getRight(), cap.getBottom(), true });
    g.fillEllipse (cap);
    g.setColour (Colours::white.withAlpha (.35f)); g.drawEllipse (cap.reduced (1), 1);
    auto cc = cap.getCentre(); g.setColour (amber);
    g.drawLine ({ cc.getPointOnCircumference (rad * .2f, a), cc.getPointOnCircumference (rad * .68f, a) }, 4);
    Path arc; arc.addCentredArc (c.x, c.y, rad + 4, rad + 4, 0, a0, a, true); g.strokePath (arc, PathStrokeType (2.5f));
  }
  void drawButtonBackground (Graphics& g, Button& b, const Colour&, bool, bool down) override {
    auto r = b.getLocalBounds().toFloat().reduced (2); bool sel = b.getToggleState();
    auto base = Colour (sel ? 0xff8a6a14 : 0xff33332f); float dy = down || sel ? 2.f : 0.f;
    g.setColour (Colours::black.withAlpha (.7f)); g.fillRoundedRectangle (r.withTrimmedTop (4), 4);
    g.setGradientFill ({ base.brighter (.4f), 0, r.getY(), base.darker (.4f), 0, r.getBottom(), false });
    g.fillRoundedRectangle (r.withTrimmedBottom (4).translated (0, dy), 4);
  }
  Font getTextButtonFont (TextButton&, int) override { return Font (font (17)); }
};

struct Ed : AudioProcessorEditor, Timer {
  Larp& p; Look look; int sel = 0; float level = 0;
  OwnedArray<Slider> knobs; OwnedArray<Label> names; OwnedArray<AudioProcessorValueTreeState::SliderAttachment> sa;
  TextButton tab[6]; TextButton power { "ENCENDIDO" }, pick { "PONER FONDO" }, clear { "QUITAR FONDO" }, reset { "REINICIAR" }, resetAll { "TODO" };
  dsp::FFT fft { 11 };
  dsp::WindowingFunction<float> win { 2048, dsp::WindowingFunction<float>::hann };
  float data[4096] {}, spec[231] {};
  Image bg;
  std::unique_ptr<FileChooser> chooser;
  std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> pa;
  Ed (Larp& pr) : AudioProcessorEditor (pr), p (pr) {
    setLookAndFeel (&look);
    for (auto& q : params) {
      auto* s = knobs.add (new Slider (Slider::RotaryHorizontalVerticalDrag, Slider::TextBoxBelow));
      addChildComponent (s); sa.add (new AudioProcessorValueTreeState::SliderAttachment (p.state, q.id, *s));
      s->setDoubleClickReturnValue (true, q.def);
      auto* l = names.add (new Label ({}, q.name)); addChildComponent (l);
      l->setJustificationType (Justification::centred); l->setColour (Label::textColourId, ink); l->setFont (Font (font (14)));
    }
    for (int m = 0; m < 6; ++m) { addAndMakeVisible (tab[m]); tab[m].setButtonText (mods[m]); tab[m].onClick = [this, m] { select (m); }; }
    addAndMakeVisible (power); power.setClickingTogglesState (true);
    addAndMakeVisible (pick); addAndMakeVisible (clear);
    pick.onClick = [this] {
      chooser = std::make_unique<FileChooser> ("Elige una imagen", File(), "*.png;*.jpg;*.jpeg");
      chooser->launchAsync (FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles, [this] (const FileChooser& fc) {
        auto f = fc.getResult();
        if (! f.existsAsFile()) return;
        p.state.state.setProperty ("bg", f.getFullPathName(), nullptr);
        loadBg();
      });
    };
    clear.onClick = [this] { p.state.state.removeProperty ("bg", nullptr); loadBg(); };
    addAndMakeVisible (reset); addAndMakeVisible (resetAll);
    reset.onClick = [this] { resetKnobs (sel); };
    resetAll.onClick = [this] { resetKnobs (-1); };
    loadBg();
    setSize (960, 680); select (0); startTimerHz (30);
  }
  ~Ed() override { setLookAndFeel (nullptr); }
  void resetKnobs (int m) {
    for (auto& q : params)
      if (m < 0 || q.mod == m)
        if (auto* a = p.state.getParameter (q.id)) { a->beginChangeGesture(); a->setValueNotifyingHost (a->getDefaultValue()); a->endChangeGesture(); }
  }
  void loadBg() {
    auto path = p.state.state.getProperty ("bg").toString();
    bg = path.isEmpty() ? Image() : ImageFileFormat::loadFrom (File (path));
    repaint();
  }
  void select (int m) {
    sel = m; pa.reset();
    pa = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment> (p.state, "on" + String (m), power);
    for (int i = 0; i < 6; ++i) tab[i].setToggleState (i == m, dontSendNotification);
    int k = 0;
    for (int i = 0; i < knobs.size(); ++i) {
      bool vis = params[i].mod == m; knobs[i]->setVisible (vis); names[i]->setVisible (vis);
      if (! vis) continue;
      if (m == 0) {
        bool cut = k >= 10;
        int col = cut ? (k - 10) * 4 : k / 2, x = 250 + col * 138;
        int y = cut ? 582 : 332 + (k % 2) * 122;
        names[i]->setBounds (x, y, 138, 18); knobs[i]->setBounds (x, y + 18, 138, cut ? 78 : 102); ++k;
        continue;
      }
      int cols = 4, x = 250 + (k % cols) * (690 / cols), y = 320 + (k / cols) * 160;
      names[i]->setBounds (x, y, 690 / cols, 20); knobs[i]->setBounds (x, y + 20, 690 / cols, 125); ++k;
    }
    repaint();
  }
  void resized() override { for (int m = 0; m < 6; ++m) tab[m].setBounds (20, 90 + m * 58, 210, 52); power.setBounds (20, 460, 210, 46); reset.setBounds (20, 512, 103, 42); resetAll.setBounds (127, 512, 103, 42); pick.setBounds (20, 560, 210, 42); clear.setBounds (20, 608, 210, 42); }
  void timerCallback() override { level = jmax (p.meter.load(), level * .85f);
    if (p.ready.load()) {
      std::fill (data, data + 4096, 0.f); std::copy (p.snap, p.snap + 2048, data); p.ready = false;
      win.multiplyWithWindowingTable (data, 2048); fft.performFrequencyOnlyForwardTransform (data);
    } else for (auto& d : data) d *= .7f;
    for (int i = 0; i < 231; ++i) {
      auto bin = [this] (int px) { return jlimit (1, 1023, (int) (20 * std::pow (1000.0, px / 690.0) * 2048 / p.sr)); };
      int a = bin (i * 3), b = jmax (a, bin (i * 3 + 3));
      float m = 0; for (int k = a; k <= b; ++k) m = jmax (m, data[k]);
      float t = jlimit (0.f, 1.f, (Decibels::gainToDecibels (m / 1024, -100.f) + 80) / 80);
      spec[i] = jmax (t, spec[i] - .03f);
    }
    repaint();
  }
  void paint (Graphics& g) override {
    g.setGradientFill ({ Colour (0xffb4b4ae), 690, 40, Colour (0xff1d1d1b), 200, 520, true }); g.fillAll();
    g.setGradientFill ({ Colour (0xccb8921f), 0, 680, Colour (0x00b8921f), 420, 360, false }); g.fillAll();
    if (bg.isValid()) { g.drawImage (bg, getLocalBounds().toFloat(), RectanglePlacement::fillDestination);
                        g.setColour (Colours::black.withAlpha (.35f)); g.fillAll(); }
    g.setColour (ink); g.setFont (font (42)); g.drawText ("LARPMIXER", 24, 20, 320, 46, Justification::left);
    g.setColour (amber); g.fillRect (24, 68, 220, 3);
    g.setColour (Colours::black.withAlpha (.7f)); g.fillRect (720, 36, 220, 16);
    g.setColour (level > 1 ? Colours::red : amber); g.fillRect (720.f, 36.f, 220 * jlimit (0.f, 1.f, (Decibels::gainToDecibels (level) + 60) / 60), 16.f);
    Rectangle<float> gr (250, 90, 690, 215);
    g.setColour (Colours::black.withAlpha (.75f)); g.fillRoundedRectangle (gr, 6);
    g.setColour (Colours::white.withAlpha (.2f)); g.drawHorizontalLine ((int) gr.getCentreY(), gr.getX(), gr.getRight());
    Path area; area.startNewSubPath (gr.getX(), gr.getBottom());
    for (int i = 0; i < 231; ++i) area.lineTo (gr.getX() + i * 3, gr.getBottom() - spec[i] * (gr.getHeight() - 4));
    area.lineTo (gr.getRight(), gr.getBottom()); area.closeSubPath();
    g.setColour (ink.withAlpha (.28f)); g.fillPath (area);
    if (sel == 0) {
      const char* band[] = {"GRAVES", "MEDIOS GRAVES", "MEDIOS", "MEDIOS AGUDOS", "AGUDOS"};
      g.setFont (font (18));
      for (int i = 0; i < 5; ++i) {
        g.setColour (Colours::black.withAlpha (.35f)); g.fillRoundedRectangle (253.f + i * 138, 310.f, 132.f, 266.f, 6);
        g.setColour (amber); g.drawText (band[i], 250 + i * 138, 312, 138, 20, Justification::centred);
      }
    }
    dsp::IIR::Coefficients<float> c[10]; for (int i = 0; i < 10; ++i) c[i] = p.eq (i);
    Path path;
    for (int x = 0; x <= 690; x += 3) {
      double hz = 20 * std::pow (1000.0, x / 690.0), mag = 1;
      for (int i = 0; i < 10; ++i) if (p.on (i < 7 ? 0 : 5)) mag *= c[i].getMagnitudeForFrequency (hz, p.sr);
      float y = gr.getCentreY() - jlimit (-24.f, 24.f, (float) Decibels::gainToDecibels (mag)) / 24 * 100;
      if (x == 0) path.startNewSubPath (gr.getX(), y); else path.lineTo (gr.getX() + x, y);
    }
    g.setColour (amber); g.strokePath (path, PathStrokeType (3));
  }
};
AudioProcessorEditor* Larp::createEditor() { return new Ed (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Larp(); }

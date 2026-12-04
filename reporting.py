from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from xml.sax.saxutils import escape
import pandas as pd

def company_story(summary, charts, config, label, start, end):
    styles=getSampleStyleSheet(); story=[]
    def p(text,style='BodyText'): story.append(Paragraph(escape(str(text)),styles[style]))
    def table(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17344d')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#edf2f6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7)])); story.append(t)
    def image(path):
        im=Image(str(path)); ratio=min(510/im.imageWidth,470/im.imageHeight); im.drawWidth=im.imageWidth*ratio; im.drawHeight=im.imageHeight*ratio; story.append(im)
    p(label,'Title'); p('Company analysis','Heading2'); p(f'Report interval: {start:%Y-%m-%d} to {end:%Y-%m-%d}')
    p('Latest regime assessment','Heading2')
    rows=[['Window','H','Velocity','Acceleration','Regime']]
    for r in summary.itertuples(): rows.append([str(r.Window),f'{r.H:.3f}',f'{r.Velocity:+.6f}',f'{r.Acceleration:+.6f}',r.Regime])
    table(rows,[65,65,100,110,170]); story.append(Spacer(1,10))
    for r in summary.itertuples(): p(f'{r.Window} sessions ({r.Date:%Y-%m-%d}): {r.Description}.')
    p('Period statistics','Heading2'); rows=[['Window','Mean H','Min','Max','Change','P / N / A (%)']]
    for r in summary.itertuples(): rows.append([str(r.Window),f'{r.Mean:.3f}',f'{r.Minimum:.3f}',f'{r.Maximum:.3f}',f'{r.Change:+.3f}',f'{r.Persistent_pct:.0f} / {r.Neutral_pct:.0f} / {r.Anti_persistent_pct:.0f}'])
    table(rows,[65,70,65,65,75,170]); p('P / N / A = persistent / neutral / anti-persistent share of valid observations.')
    p('Method and limitations','Heading2'); p(f'Log-price increment standard deviation scaling; lags 2 through min(50, window // 5), using {"common" if config.common_lags else "window-specific"} lag ranges. Trailing smoothing: {config.smooth} sessions; derivative interval: {config.step} sessions. H thresholds: {config.lower}, {config.upper}; velocity tolerance: {config.v_tol}; acceleration tolerance: {config.a_tol}. Thresholds are heuristic. Overlapping windows and changing lag ranges affect comparability. H and its derivatives do not predict price direction. No trading performance or statistical significance is established.')
    for chart in charts:
        story.append(PageBreak()); p(chart.stem.replace('_',' ').title(),'Heading1'); p(label); image(chart)
    return story

def build_pdf(path, story):
    def footer(canvas,doc):
        canvas.setFont('Helvetica',9); canvas.setFillColor(colors.HexColor('#526477')); canvas.drawString(50,30,'FRACTAL MARKET ANALYSIS'); canvas.drawRightString(562,30,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=letter,rightMargin=45,leftMargin=45,topMargin=40,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer)

def write_combined_report(path, sections, failures, config, demo=False):
    styles=getSampleStyleSheet()
    story=[Paragraph('Fractal market analysis',styles['Title']),Paragraph('Multi-company comparison'+(' | SYNTHETIC DEMO' if demo else ''),styles['Heading2']),Paragraph('Latest available H by estimation window. Dates may differ by ticker. Dash indicates insufficient history.',styles['BodyText'])]
    rows=[['Ticker','As of']+[f'H {w}' for w in config.windows]]
    for summary,charts,cfg,label,start,end in sections:
        values=summary.set_index('Window').H
        rows.append([cfg.ticker,end.strftime('%Y-%m-%d')]+[f'{values[w]:.3f}' if w in values else '-' for w in config.windows])
    t=Table(rows,colWidths=[75,95]+[340/len(config.windows)]*len(config.windows),repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17344d')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#edf2f6')]),('BOTTOMPADDING',(0,0),(-1,-1),9)])); story.append(t)
    story.append(Paragraph('Section order: '+escape(', '.join(s[2].ticker for s in sections)),styles['BodyText']))
    for ticker,reason in failures.items(): story.append(Paragraph(escape(f'Unavailable: {ticker}: {reason}'),styles['BodyText']))
    for section in sections:
        story.append(PageBreak()); story.extend(company_story(*section))
    build_pdf(path,story)

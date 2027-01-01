"""Everything the texts show: results/page.json and the pictures in docs/images/.

Numbers are computed in page_numbers.py and drawn in main_picture.py, card.py and page_charts.py. The look is in dark.py,
card.css and plate.py. The card needs pandoc and Chrome; without them the stored card stays as it is.
"""
import card
import main_picture
import page_charts
import page_numbers

if __name__ == "__main__":
    known = page_numbers.main()
    for draw in (*page_charts.CHARTS, main_picture.main_picture, card.card):
        draw(known)
        print(draw.__name__)

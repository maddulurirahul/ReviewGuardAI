def page_items(items, start, page_size):
    end = start + page_size
    return items[start:end]

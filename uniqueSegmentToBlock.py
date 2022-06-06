

def uniqueSegmentToBlock(segmentlist, segmentToBlock):
    """
    keep only the last segment of those segments associated to the same block.

    :param segmentlist: list of segments, each segment is represented by two numbers, left col and right col number.
    :param segmentToBlock: associated block id for each segment, -1 means not associated
    :return: unique segment lists, and block ids, and their indices in the input segment list.
    """
    newSegmentList = []
    newSegmentToBlockList = []
    oldSegmentIndices = []
    lastbi = -1000

    for si, bi in reversed(list(enumerate(segmentToBlock))):
        if bi == -1:
            oldSegmentIndices.append(si)
        else:
            if bi != lastbi:
                oldSegmentIndices.append(si)
            else:
                pass

        lastbi = bi
    oldSegmentIndices.sort()

    for i, si in enumerate(oldSegmentIndices):
        newSegmentList.append(segmentlist[si])
        newSegmentToBlockList.append(segmentToBlock[si])

    return newSegmentList, newSegmentToBlockList, oldSegmentIndices


def testUniqueSegmentToBlock():
    segmentlist = [[1, 3], [5, 7], [12, 15], [16, 19], [21, 23]]
    segmentToBlock = [2, 3, 3, -1, -1]

    newsegmentlist, newSegmentToBlock, oldSegmentIndices = uniqueSegmentToBlock(segmentlist, segmentToBlock)

    assert oldSegmentIndices == [0, 2, 3, 4]
    print('new segment list {}'.format(newsegmentlist))
    print('new segment to block {}'.format(newSegmentToBlock))


    segmentlist = [[1, 3], [5, 7], [12, 15], [16, 19], [21, 23], [25, 29]]
    segmentToBlock = [-1, -1, 2, 2, 3, 3]

    newsegmentlist, newSegmentToBlock, oldSegmentIndices = uniqueSegmentToBlock(segmentlist, segmentToBlock)

    assert oldSegmentIndices == [0, 1, 3, 5]
    print('new segment list {}'.format(newsegmentlist))
    print('new segment to block {}'.format(newSegmentToBlock))


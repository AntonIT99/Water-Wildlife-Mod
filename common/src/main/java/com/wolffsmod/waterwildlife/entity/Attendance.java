package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.nbt.CompoundTag;

/**
 * Why an animal is here that came for an event.
 *
 * @param number
 *            tells the event from the next of its kind in the same region
 * @param regionX
 *            of the region in which the event is, whether or not the animal is still there
 * @param place
 *            where all meet, or null if they are anywhere in the region
 * @param isOver
 *            whether it has nothing more to do here and goes as soon as nobody sees it
 */
public record Attendance(WaterEvent event, long number, int regionX, int regionZ, @Nullable BlockPos place, boolean isOver)
{
    private static final String EVENT_TAG = "Event";
    private static final String NUMBER_TAG = "Number";
    private static final String X_TAG = "X";
    private static final String Z_TAG = "Z";
    private static final String PLACE_TAG = "Place";

    public Attendance over()
    {
        return new Attendance(this.event, this.number, this.regionX, this.regionZ, this.place, true);
    }

    /** Whether it is the same event, over or not. */
    public boolean isFor(WaterEvent event, long number, int regionX, int regionZ)
    {
        return this.event == event && this.number == number && this.regionX == regionX && this.regionZ == regionZ;
    }

    CompoundTag write()
    {
        CompoundTag tag = new CompoundTag();
        tag.putString(EVENT_TAG, this.event.id());
        tag.putLong(NUMBER_TAG, this.number);
        tag.putInt(X_TAG, this.regionX);
        tag.putInt(Z_TAG, this.regionZ);
        if (this.place != null)
            tag.putLong(PLACE_TAG, this.place.asLong());
        return tag;
    }

    /** Null if there is no such event any more. */
    @Nullable
    static Attendance read(CompoundTag tag)
    {
        for (WaterEvent event : WaterEvent.values())
            if (event.id().equals(tag.getString(EVENT_TAG)))
                return new Attendance(event, tag.getLong(NUMBER_TAG), tag.getInt(X_TAG), tag.getInt(Z_TAG), tag.contains(PLACE_TAG) ? BlockPos.of(tag.getLong(PLACE_TAG)) : null, false);
        return null;
    }
}

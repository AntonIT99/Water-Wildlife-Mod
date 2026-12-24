package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Snowtrout, Schneeforelle, truite des neiges. A carp, not a trout, of the torrents of the Himalaya. */
public class SnowTrout extends WildFish
{
    public SnowTrout(EntityType<? extends SnowTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SNOW_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.snow_trout.";
    }
}

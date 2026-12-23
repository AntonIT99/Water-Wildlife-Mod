package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sockeye salmon, Rotlachs, saumon rouge. Comes back from the sea to spawn, red with a green head. */
public class SockeyeSalmon extends WildFish
{
    public SockeyeSalmon(EntityType<? extends SockeyeSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOCKEYE_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sockeye_salmon.";
    }
}

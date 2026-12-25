package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bigeye trevally, Großaugen-Stachelmakrele, carangue vorace. Circles in walls of silver by day. */
public class BigeyeTrevally extends WildFish
{
    public BigeyeTrevally(EntityType<? extends BigeyeTrevally> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BIGEYE_TREVALLY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bigeye_trevally.";
    }
}

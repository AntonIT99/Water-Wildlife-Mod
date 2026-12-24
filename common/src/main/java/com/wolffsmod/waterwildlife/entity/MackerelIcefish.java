package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mackerel icefish, Bändereisfisch, poisson des glaces antarctique. Silver, with clear blood. */
public class MackerelIcefish extends WildFish
{
    public MackerelIcefish(EntityType<? extends MackerelIcefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MACKEREL_ICEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mackerel_icefish.";
    }
}

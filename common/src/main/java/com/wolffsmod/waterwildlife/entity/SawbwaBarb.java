package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sawbwa Barb, Sawbwa-Barbe, Barbeau sawbwa. */
public class SawbwaBarb extends WildFish
{
    public SawbwaBarb(EntityType<? extends SawbwaBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SAWBWA_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sawbwa_barb.";
    }
}

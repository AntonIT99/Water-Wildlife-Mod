package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mahi-mahi or common dolphinfish, Goldmakrele, coryphène. */
public class MahiMahi extends WildFish
{
    public MahiMahi(EntityType<? extends MahiMahi> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MAHI_MAHI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mahi_mahi.";
    }
}

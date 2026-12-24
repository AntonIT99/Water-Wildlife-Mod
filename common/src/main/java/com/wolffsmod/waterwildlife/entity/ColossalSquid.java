package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Colossal squid, Koloss-Kalmar, calmar colossal. The heaviest animal without a backbone, in the depths around Antarctica. */
public class ColossalSquid extends WildFish
{
    public ColossalSquid(EntityType<? extends ColossalSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COLOSSAL_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.colossal_squid.";
    }
}

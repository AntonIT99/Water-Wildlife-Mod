package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific saury, Pazifischer Makrelenhecht, balaou du Japon. Skims over the surface in huge shoals; the sanma of Japan. */
public class PacificSaury extends WildFish
{
    public PacificSaury(EntityType<? extends PacificSaury> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_SAURY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_saury.";
    }
}

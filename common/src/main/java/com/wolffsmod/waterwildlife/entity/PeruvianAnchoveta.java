package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Peruvian anchoveta, Peruanische Sardelle, anchois du Pérou. No other wild fish is caught in such numbers. */
public class PeruvianAnchoveta extends WildFish
{
    public PeruvianAnchoveta(EntityType<? extends PeruvianAnchoveta> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PERUVIAN_ANCHOVETA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.peruvian_anchoveta.";
    }
}

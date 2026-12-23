package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European seabass, Wolfsbarsch, bar commun. Hunts along the shore, the young together, the old alone. */
public class EuropeanSeabass extends WildFish
{
    public EuropeanSeabass(EntityType<? extends EuropeanSeabass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_SEABASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_seabass.";
    }
}

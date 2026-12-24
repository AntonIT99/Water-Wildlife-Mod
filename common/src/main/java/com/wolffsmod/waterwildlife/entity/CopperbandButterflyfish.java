package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Copperband butterflyfish, Kupferstreifen-Pinzettfisch, chelmon à bec médiocre. Copper bands and a long snout. */
public class CopperbandButterflyfish extends WildFish
{
    public CopperbandButterflyfish(EntityType<? extends CopperbandButterflyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COPPERBAND_BUTTERFLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.copperband_butterflyfish.";
    }
}

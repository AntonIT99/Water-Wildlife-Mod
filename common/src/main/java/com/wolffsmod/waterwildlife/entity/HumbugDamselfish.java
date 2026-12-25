package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humbug damselfish, Dreibinden-Preußenfisch, demoiselle à queue blanche. Never far from its coral. */
public class HumbugDamselfish extends WildFish
{
    public HumbugDamselfish(EntityType<? extends HumbugDamselfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMBUG_DAMSELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humbug_damselfish.";
    }
}

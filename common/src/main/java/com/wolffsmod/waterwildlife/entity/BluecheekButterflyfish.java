package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluecheek butterflyfish, Maskenfalterfisch, poisson-papillon demi-masqué. Goes about in pairs. */
public class BluecheekButterflyfish extends WildFish
{
    public BluecheekButterflyfish(EntityType<? extends BluecheekButterflyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUECHEEK_BUTTERFLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluecheek_butterflyfish.";
    }
}

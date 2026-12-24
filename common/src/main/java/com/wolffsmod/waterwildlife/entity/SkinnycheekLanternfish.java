package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Skinnycheek lanternfish, Rotmeer-Laternenfisch, lanterne de la mer Rouge. Dense swarms light up the depths of the Red Sea. */
public class SkinnycheekLanternfish extends WildFish
{
    public SkinnycheekLanternfish(EntityType<? extends SkinnycheekLanternfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SKINNYCHEEK_LANTERNFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.skinnycheek_lanternfish.";
    }
}

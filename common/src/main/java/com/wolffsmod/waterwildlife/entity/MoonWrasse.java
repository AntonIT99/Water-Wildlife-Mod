package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Moon wrasse, Mondsichel-Lippfisch, girelle paon. Always on the move over the reef. */
public class MoonWrasse extends WildFish
{
    public MoonWrasse(EntityType<? extends MoonWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MOON_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.moon_wrasse.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humphead or Napoleon wrasse, Napoleon-Lippfisch, napoléon. The largest of all wrasses. */
public class HumpheadWrasse extends WildFish
{
    public HumpheadWrasse(EntityType<? extends HumpheadWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMPHEAD_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humphead_wrasse.";
    }
}

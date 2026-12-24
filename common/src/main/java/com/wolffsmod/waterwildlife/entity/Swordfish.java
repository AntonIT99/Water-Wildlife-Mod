package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Swordfish, Schwertfisch, espadon. A flat sword as long as a third of the fish. */
public class Swordfish extends WildFish
{
    public Swordfish(EntityType<? extends Swordfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SWORDFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.swordfish.";
    }
}

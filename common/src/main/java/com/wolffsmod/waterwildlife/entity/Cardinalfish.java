package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cardinalfish, Meerbarbenkönig, apogon. Hangs in the mouth of a cave; the father broods the eggs in his mouth. */
public class Cardinalfish extends WildFish
{
    public Cardinalfish(EntityType<? extends Cardinalfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CARDINALFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cardinalfish.";
    }
}

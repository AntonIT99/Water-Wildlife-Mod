package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Five-spotted wrasse, Fünffleckiger Lippfisch, crénilabre à cinq taches. Marbled like the algae it lives in. */
public class FiveSpottedWrasse extends WildFish
{
    public FiveSpottedWrasse(EntityType<? extends FiveSpottedWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FIVE_SPOTTED_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.five_spotted_wrasse.";
    }
}

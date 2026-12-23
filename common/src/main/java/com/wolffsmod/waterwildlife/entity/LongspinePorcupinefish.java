package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Long-spine porcupinefish, Braunflecken-Igelfisch, poisson porc-épic à taches. Blows itself up in fright. */
public class LongspinePorcupinefish extends WildFish
{
    public LongspinePorcupinefish(EntityType<? extends LongspinePorcupinefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONGSPINE_PORCUPINEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.longspine_porcupinefish.";
    }
}
